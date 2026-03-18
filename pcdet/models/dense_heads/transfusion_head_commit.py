import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import kaiming_normal_
from ..model_utils.transfusion_utils import clip_sigmoid
from ..model_utils.basic_block_2d import BasicBlock2D
from ..model_utils.transfusion_utils import PositionEmbeddingLearned, TransformerDecoderLayer
from .target_assigner.hungarian_assigner import HungarianAssigner3D
from ...utils import loss_utils
from ..model_utils import centernet_utils
from ..model_utils import model_nms_utils


class SeparateHead_Transfusion(nn.Module):
    """
    解耦预测头：为检测任务的各个属性（如中心、尺寸、旋转）提供独立的卷积分支。
    """
    def __init__(self, input_channels, head_channels, kernel_size, sep_head_dict, init_bias=-2.19, use_bias=False):
        super().__init__()
        self.sep_head_dict = sep_head_dict

        # 遍历配置字典，动态生成预测分支（例如 heatmap, center, height, dim, rot, vel）
        for cur_name in self.sep_head_dict:
            output_channels = self.sep_head_dict[cur_name]['out_channels']
            num_conv = self.sep_head_dict[cur_name]['num_conv']

            fc_list = []
            for k in range(num_conv - 1):
                # 构建前 num_conv-1 层：1D卷积 + BN + ReLU
                fc_list.append(nn.Sequential(
                    nn.Conv1d(input_channels, head_channels, kernel_size, stride=1, padding=kernel_size//2, bias=use_bias),
                    nn.BatchNorm1d(head_channels),
                    nn.ReLU()
                ))
            # 最后一层卷积，输出到目标维度（不带激活）
            fc_list.append(nn.Conv1d(head_channels, output_channels, kernel_size, stride=1, padding=kernel_size//2, bias=True))
            fc = nn.Sequential(*fc_list)
            
            # 针对热力图分支执行特殊的偏置初始化，防止训练初期产生大量噪声预测
            if 'heatmap' in cur_name:
                fc[-1].bias.data.fill_(init_bias)
            else:
                # 对其他回归分支执行 Kaiming 正态初始化
                for m in fc.modules():
                    if isinstance(m, nn.Conv2d):
                        kaiming_normal_(m.weight.data)
                        if hasattr(m, "bias") and m.bias is not None:
                            nn.init.constant_(m.bias, 0)

            # 将构建好的模块挂载为类属性
            self.__setattr__(cur_name, fc)

    def forward(self, x):
        ret_dict = {}
        # 将输入特征送入各个子分支进行预测
        for cur_name in self.sep_head_dict:
            ret_dict[cur_name] = self.__getattr__(cur_name)(x)
        return ret_dict


class TransFusionHead(nn.Module):
    """
    TransFusion 检测头实现。
    主要思想：利用热力图峰值初始化 Query，再通过 Transformer Decoder 与特征图交互精细化检测框。
    """
    def __init__(
        self,
        model_cfg, input_channels, num_class, class_names, grid_size, point_cloud_range, voxel_size, predict_boxes_when_training=True,
    ):
        super(TransFusionHead, self).__init__()

        # --- 1. 基础空间参数设置 ---
        self.grid_size = grid_size # 网格尺寸
        self.point_cloud_range = point_cloud_range # 点云范围 [min_x, min_y, min_z, max_x, max_y, max_z]
        self.voxel_size = voxel_size # 体素大小 [res_x, res_y, res_z]
        self.num_classes = num_class # 类别总数

        self.model_cfg = model_cfg
        self.feature_map_stride = self.model_cfg.TARGET_ASSIGNER_CONFIG.get('FEATURE_MAP_STRIDE', None) # 特征图下采样倍数
        self.dataset_name = self.model_cfg.TARGET_ASSIGNER_CONFIG.get('DATASET', 'nuScenes')

        hidden_channel = self.model_cfg.HIDDEN_CHANNEL # Transformer 隐藏层维度
        self.num_proposals = self.model_cfg.NUM_PROPOSALS # 选取的 Query 数量 (通常 200)
        self.bn_momentum = self.model_cfg.BN_MOMENTUM
        self.nms_kernel_size = self.model_cfg.NMS_KERNEL_SIZE # 热力图 NMS 的核大小

        # 采样窗口：用于 Cross-Attention 在 Query 坐标周围采样 Key
        self.query_radius = 20
        self.query_range = torch.arange(-self.query_radius, self.query_radius+1)
        self.query_r_coor_x, self.query_r_coor_y = torch.meshgrid(self.query_range, self.query_range) 

        num_heads = self.model_cfg.NUM_HEADS
        dropout = self.model_cfg.DROPOUT
        activation = self.model_cfg.ACTIVATION
        ffn_channel = self.model_cfg.FFN_CHANNEL

        # --- 2. 损失函数初始化 ---
        loss_cls = self.model_cfg.LOSS_CONFIG.LOSS_CLS
        self.use_sigmoid_cls = loss_cls.get("use_sigmoid", False)
        if not self.use_sigmoid_cls:
            self.num_classes += 1 # 如果不使用 Sigmoid，则包含背景类
        self.loss_cls = loss_utils.SigmoidFocalClassificationLoss(gamma=loss_cls.gamma, alpha=loss_cls.alpha)
        self.loss_cls_weight = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['cls_weight']
        self.loss_bbox = loss_utils.L1Loss()
        self.loss_bbox_weight = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['bbox_weight']
        self.loss_heatmap = loss_utils.GaussianFocalLoss() # 高斯热力图焦点损失
        self.loss_heatmap_weight = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['hm_weight']
        self.loss_iou_rescore_weight = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['loss_iou_rescore_weight']

        self.code_size = 10 # 回归编码大小 [center_x, center_y, z, w, l, h, sin, cos, vel_x, vel_y]

        # --- 3. 网络结构组件 ---
        # 共享卷积：提取 BEV 特征
        self.shared_conv = nn.Conv2d(in_channels=input_channels, out_channels=hidden_channel, kernel_size=3, padding=1)
        
        # 热力图预测分支：用于获取种子点 (Object Seeds)
        layers = []
        layers.append(BasicBlock2D(hidden_channel, hidden_channel, kernel_size=3, padding=1, bias=True))
        layers.append(nn.Conv2d(in_channels=hidden_channel, out_channels=num_class, kernel_size=3, padding=1))
        self.heatmap_head = nn.Sequential(*layers)
        
        # 类别编码：将分类信息投影到特征空间
        self.class_encoding = nn.Conv1d(num_class, hidden_channel, 1)

        # Transformer 解码器层：核心交互层
        self.decoder = TransformerDecoderLayer(hidden_channel, num_heads, ffn_channel, dropout, activation,
                self_posembed=PositionEmbeddingLearned(2, hidden_channel), # 自注意力位置编码
                cross_posembed=PositionEmbeddingLearned(2, hidden_channel), # 交叉注意力位置编码
            )
            
        # 预测头：解耦输出各个属性
        heads = copy.deepcopy(self.model_cfg.SEPARATE_HEAD_CFG.HEAD_DICT)
        heads['heatmap'] = dict(out_channels=self.num_classes, num_conv=self.model_cfg.NUM_HM_CONV)
        self.prediction_head = SeparateHead_Transfusion(hidden_channel, 64, 1, heads, use_bias=True)

        self.init_weights()
        # 匈牙利匹配器：用于分配预测 Query 与 GT 框的一一对应关系
        self.bbox_assigner = HungarianAssigner3D(**self.model_cfg.TARGET_ASSIGNER_CONFIG.HUNGARIAN_ASSIGNER)

        # 构建 BEV 特征图坐标网格：[1, H*W, 2]
        x_size = self.grid_size[0] // self.feature_map_stride
        y_size = self.grid_size[1] // self.feature_map_stride
        self.bev_pos = self.create_2D_grid(x_size, y_size)

        self.forward_ret_dict = {}

    def create_2D_grid(self, x_size, y_size):
        """ 生成标准的 2D 网格坐标，归一化到特征图尺度 """
        meshgrid = [[0, x_size - 1, x_size], [0, y_size - 1, y_size]]
        batch_x, batch_y = torch.meshgrid(
            *[torch.linspace(it[0], it[1], it[2]) for it in meshgrid]
        )
        batch_x = batch_x + 0.5 # 移至像素中心
        batch_y = batch_y + 0.5
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)[None] # (1, 2, H, W)
        coord_base = coord_base.view(1, 2, -1).permute(0, 2, 1) # (1, H*W, 2)
        return coord_base

    def init_weights(self):
        """ 初始化权值：Transformer 使用 Xavier，BN 使用配置的动量 """
        for m in self.decoder.parameters():
            if m.dim() > 1:
                nn.init.xavier_uniform_(m)
        if hasattr(self, "query"):
            nn.init.xavier_normal_(self.query)
        self.init_bn_momentum()

    def init_bn_momentum(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.momentum = self.bn_momentum

    def predict(self, inputs):
        """
        TransFusion 预测核心流程
        """
        batch_size = inputs.shape[0]
        lidar_feat = self.shared_conv(inputs) # 1. 卷积提取特征 (B, C, H, W)

        # 展平特征准备采集 Query
        lidar_feat_flatten = lidar_feat.view(
            batch_size, lidar_feat.shape[1], -1
        ) # (B, C, H*W)
        bev_pos = self.bev_pos.repeat(batch_size, 1, 1).to(lidar_feat.device)

        # --- A. 种子点提取与 Query 初始化 ---
        dense_heatmap = self.heatmap_head(lidar_feat)
        heatmap = dense_heatmap.detach().sigmoid()
        
        # 局部 Max Pooling NMS，保留热力图峰值点
        x_grid, y_grid = heatmap.shape[-2:]
        padding = self.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        local_max_inner = F.max_pool2d(
            heatmap, kernel_size=self.nms_kernel_size, stride=1, padding=0
        )
        local_max[:, :, padding:(-padding), padding:(-padding)] = local_max_inner
        
        # 对特定类别（如行人、锥桶）应用特殊的抑制逻辑（nuScenes/Waymo）
        if self.dataset_name == "nuScenes":
            local_max[ :, 8, ] = F.max_pool2d(heatmap[:, 8], kernel_size=1, stride=1, padding=0)
            local_max[ :, 9, ] = F.max_pool2d(heatmap[:, 9], kernel_size=1, stride=1, padding=0)
        elif self.dataset_name == "Waymo":
            local_max[ :, 1, ] = F.max_pool2d(heatmap[:, 1], kernel_size=1, stride=1, padding=0)
            local_max[ :, 2, ] = F.max_pool2d(heatmap[:, 2], kernel_size=1, stride=1, padding=0)
            
        heatmap = heatmap * (heatmap == local_max) # 非峰值点置零
        heatmap = heatmap.view(batch_size, heatmap.shape[1], -1)
 
        # 选取全图得分最高的前 num_proposals 个作为初始 Query
        top_proposals = heatmap.view(batch_size, -1).argsort(dim=-1, descending=True)[
            ..., : self.num_proposals
        ]
        top_proposals_class = top_proposals // heatmap.shape[-1] # 获取类别
        top_proposals_index = top_proposals % heatmap.shape[-1] # 获取空间索引
        
        # 提取对应索引处的特征
        query_feat = lidar_feat_flatten.gather(
            index=top_proposals_index[:, None, :].expand(-1, lidar_feat_flatten.shape[1], -1),
            dim=-1,
        )
        self.query_labels = top_proposals_class

        # 添加类别嵌入 (Category Embedding)
        one_hot = F.one_hot(top_proposals_class, num_classes=self.num_classes).permute(0, 2, 1)
        query_cat_encoding = self.class_encoding(one_hot.float())
        query_feat += query_cat_encoding

        # 获取 Query 初始位置坐标
        query_pos = bev_pos.gather(
            index=top_proposals_index[:, None, :].permute(0, 2, 1).expand(-1, -1, bev_pos.shape[-1]),
            dim=1,
        )

        # --- B. 局部特征采样与 Transformer Decoder 交互 ---
        # 坐标转换（把“一维编号”变回“方格坐标”）
        top_proposals_x = top_proposals_index // x_grid
        top_proposals_y = top_proposals_index % y_grid
        
        # 在 Query 位置周围 radius 范围内采样 Key
        # 为 200 个种子点，每个点生成 41x41 个采样点的 X 和 Y 坐标；self.query_r_coor_x 是我们提前准备好的从 -20 到 20 的小网格。
        top_proposals_key_x = top_proposals_x[:, :, None, None] + self.query_r_coor_x[None, None, :, :].to(top_proposals.device)
        top_proposals_key_y = top_proposals_y[:, :, None, None] + self.query_r_coor_y[None, None, :, :].to(top_proposals.device)
        # 把 2D 坐标重新压扁成一维索引，方便去大地图里“拿”数据
        top_proposals_key_index = top_proposals_key_x.view(batch_size, top_proposals_key_x.shape[1], -1) * x_grid + top_proposals_key_y.view(batch_size, top_proposals_key_y.shape[1], -1)
        
        # 边界处理掩码：如果采样点跑到了地图外面，强行把它拉回到地图边缘（0 到 最大值之间）
        key_mask = (top_proposals_key_index < 0) + (top_proposals_key_index >= (x_grid * y_grid))
        top_proposals_key_index = torch.clamp(top_proposals_key_index, min=0, max=x_grid * y_grid-1)
        num_proposals = top_proposals_key_index.shape[1]
        
        # 采集局部 Key 特征和位置编码
        # gather 函数：根据索引，从大地图 lidar_feat_flatten 中把特征“吸”出来
        key_feat = lidar_feat_flatten.gather(index=top_proposals_key_index.view(batch_size, 1, -1).expand(-1, lidar_feat_flatten.shape[1], -1), dim=-1)
        # 同理，把这些采样点对应的位置信息也抓出来，现在，每个 Query 不再是一个孤零零的点，而是携带了一整块区域的特征。
        key_pos = bev_pos.gather(index=top_proposals_key_index.view(batch_size, 1, -1).permute(0, 2, 1).expand(-1, -1, bev_pos.shape[-1]), dim=1)
        
        # 重塑数据送入 Transformer
        # .view(...)：把原本的一维特征展平成 (Batch, 128通道, 200个Query, 1681个采样点)
        # .permute(0, 2, 1, 3)：交换维度顺序。为什么要换？因为 Transformer 希望“Query 数量”排在前面，方便后续切割。
        # .reshape：把 Batch 和 Proposal 乘起来，变成 (800, 128, 1681)。
        key_feat = key_feat.view(batch_size, lidar_feat_flatten.shape[1], num_proposals, -1).permute(0, 2, 1, 3).reshape(batch_size*num_proposals, lidar_feat_flatten.shape[1], -1)
        key_pos = key_pos.view(-1, key_pos.shape[2], key_pos.shape[-1])
        # 给无效数据打补丁，把之前记录的“哪些点超出了特征图边缘”的布尔值也压成对应的形状。
        key_padding_mask = key_mask.view(-1, key_mask.shape[-1])

        # Transformer 交互：更新 Query 特征
        query_feat_T = query_feat.permute(0, 2, 1).reshape(batch_size*num_proposals, -1, 1)
        query_pos_T = query_pos.view(-1, 1, query_pos.shape[-1])
        
        # 把数据形状调整好，送入 Transformer 解码器层
        query_feat_T = self.decoder(
            query_feat_T, key_feat, query_pos_T, key_pos, key_padding_mask
        )
        query_feat = query_feat_T.reshape(batch_size, num_proposals, 128).permute(0, 2, 1)

        # --- C. 属性分支预测 ---
        res_layer = self.prediction_head(query_feat)
        # 关键操作：预测的中心点坐标 = 热力图种子点坐标 + 预测的偏置项
        res_layer["center"] = res_layer["center"] + query_pos.permute(0, 2, 1)

        # 保留热力图质量得分
        res_layer["query_heatmap_score"] = heatmap.gather(
            index=top_proposals_index[:, None, :].expand(-1, self.num_classes, -1),
            dim=-1,
        )
        res_layer["dense_heatmap"] = dense_heatmap

        return res_layer

    def forward(self, batch_dict):
        """ 前向入口：输入为 2D 图像特征 """
        feats = batch_dict['spatial_features_2d']
        # 注意：这里进行了轴转置，将 [y, x] 排布对齐为 TransFusion 内部坐标系 [x, y]
        feats = feats.permute(0,1,3,2).contiguous()

        res = self.predict(feats)
        if not self.training:
            # 推理阶段：执行解码逻辑
            bboxes = self.get_bboxes(res)
            batch_dict['final_box_dicts'] = bboxes
        else:
            # 训练阶段：准备监督信号
            gt_boxes = batch_dict['gt_boxes']
            gt_bboxes_3d = gt_boxes[...,:-1]
            gt_labels_3d =  gt_boxes[...,-1].long() - 1 # 转为从 0 开始的类别索引
            loss, tb_dict = self.loss(gt_bboxes_3d, gt_labels_3d, res)
            batch_dict['loss'] = loss
            batch_dict['tb_dict'] = tb_dict
        return batch_dict

    def get_targets(self, gt_bboxes_3d, gt_labels_3d, pred_dicts):
        """ 汇总 Batch 中每一帧的 Target 分配结果 """
        assign_results = []
        for batch_idx in range(len(gt_bboxes_3d)):
            pred_dict = {}
            for key in pred_dicts.keys():
                pred_dict[key] = pred_dicts[key][batch_idx : batch_idx + 1]
            gt_bboxes = gt_bboxes_3d[batch_idx]
            valid_idx = []
            # 过滤无效框 (尺寸为 0 的框)
            for i in range(len(gt_bboxes)):
                if gt_bboxes[i][3] > 0 and gt_bboxes[i][4] > 0:
                    valid_idx.append(i)
            assign_result = self.get_targets_single(gt_bboxes[valid_idx], gt_labels_3d[batch_idx][valid_idx], pred_dict)
            assign_results.append(assign_result)

        # 拼接 Batch 内所有帧的结果
        res_tuple = tuple(map(list, zip(*assign_results)))
        labels = torch.cat(res_tuple[0], dim=0)
        label_weights = torch.cat(res_tuple[1], dim=0)
        bbox_targets = torch.cat(res_tuple[2], dim=0)
        bbox_weights = torch.cat(res_tuple[3], dim=0)
        num_pos = np.sum(res_tuple[4])
        matched_ious = np.mean(res_tuple[5])
        heatmap = torch.cat(res_tuple[6], dim=0)
        return labels, label_weights, bbox_targets, bbox_weights, num_pos, matched_ious, heatmap
        
    def get_targets_single(self, gt_bboxes_3d, gt_labels_3d, preds_dict):
        """
        单帧目标分配逻辑：
        1. 解码所有 Query 预测的框。
        2. 使用匈牙利分配算法 (Hungarian Matcher) 为每个 GT 寻找最佳匹配 Query。
        """
        num_proposals = preds_dict["center"].shape[-1]
        score = copy.deepcopy(preds_dict["heatmap"].detach())
        center = copy.deepcopy(preds_dict["center"].detach())
        height = copy.deepcopy(preds_dict["height"].detach())
        dim = copy.deepcopy(preds_dict["dim"].detach())
        rot = copy.deepcopy(preds_dict["rot"].detach())
        vel = copy.deepcopy(preds_dict["vel"].detach()) if "vel" in preds_dict.keys() else None

        # 将预测参数解码为 3D Tensor 框，用于匹配计算
        boxes_dict = self.decode_bbox(score, rot, dim, center, height, vel)
        bboxes_tensor = boxes_dict[0]["pred_boxes"]
        gt_bboxes_tensor = gt_bboxes_3d.to(score.device)

        # 调用匈牙利算法进行正样本分配
        assigned_gt_inds, ious = self.bbox_assigner.assign(
            bboxes_tensor, gt_bboxes_tensor, gt_labels_3d,
            score, self.point_cloud_range,
        )
        
        # 区分正样本索引和负样本索引
        pos_inds = torch.nonzero(assigned_gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(assigned_gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        pos_assigned_gt_inds = assigned_gt_inds[pos_inds] - 1
        
        # 准备 Loss 目标占位张量
        # 通常先创建一个和预测结果形状完全一致、但初始值全为 0 的张量（Tensor），这就是**“占位张量”**
        bbox_targets = torch.zeros([num_proposals, self.code_size]).to(center.device)
        bbox_weights = torch.zeros([num_proposals, self.code_size]).to(center.device)
        labels = bboxes_tensor.new_zeros(num_proposals, dtype=torch.long) + self.num_classes
        label_weights = bboxes_tensor.new_zeros(num_proposals, dtype=torch.long)

        # 为正样本生成回归目标和权重
        if len(pos_inds) > 0:
            pos_gt_bboxes = gt_bboxes_3d[pos_assigned_gt_inds.long(), :]
            bbox_targets[pos_inds, :] = self.encode_bbox(pos_gt_bboxes) # 计算编码值
            bbox_weights[pos_inds, :] = 1.0 # 只有正样本计算回归损失
            labels[pos_inds] = gt_labels_3d[pos_assigned_gt_inds]
            label_weights[pos_inds] = 1.0

        # 所有样本都计算分类损失
        if len(neg_inds) > 0:
            label_weights[neg_inds] = 1.0

        # --- 生成密集的 Gaussian Heatmap 目标 ---
        target_assigner_cfg = self.model_cfg.TARGET_ASSIGNER_CONFIG
        feature_map_size = (self.grid_size[:2] // self.feature_map_stride) 
        # 创建一张全黑的图，层数等于类别数（如 10 层）。
        heatmap = gt_bboxes_3d.new_zeros(self.num_classes, feature_map_size[1], feature_map_size[0])
        for idx in range(len(gt_bboxes_3d)):
            # 把真实车的宽度（比如 2 米）除以每个像素代表的尺寸（比如 0.1 米）再除以步长。算出这辆车在热力图上到底占几个像素。
            width = gt_bboxes_3d[idx][3] / self.voxel_size[0] / self.feature_map_stride
            length = gt_bboxes_3d[idx][4] / self.voxel_size[1] / self.feature_map_stride
            if width > 0 and length > 0:
                # 计算高斯半径：根据车的长宽计算一个合适的半径。
                radius = centernet_utils.gaussian_radius(length.view(-1), width.view(-1), target_assigner_cfg.GAUSSIAN_OVERLAP)[0]
                radius = max(target_assigner_cfg.MIN_RADIUS, int(radius))
                # 计算中心点坐标索引：把车在世界坐标系下的位置映射到热力图的网格坐标（如第 150 个像素）。
                coor_x = (gt_bboxes_3d[idx][0] - self.point_cloud_range[0]) / self.voxel_size[0] / self.feature_map_stride
                coor_y = (gt_bboxes_3d[idx][1] - self.point_cloud_range[1]) / self.voxel_size[1] / self.feature_map_stride
                center_int = torch.tensor([coor_x, coor_y], device=labels.device).to(torch.int32)
                # 将高斯圆盘绘制在热力图上：在对应类别的图层上，以 center_int 为中心，画一个半径为 radius 的高斯圆盘
                centernet_utils.draw_gaussian_to_heatmap(heatmap[gt_labels_3d[idx]], center_int[[1,0]], radius)

        return (labels[None], label_weights[None], bbox_targets[None], bbox_weights[None], int(pos_inds.shape[0]), float(ious[pos_inds].sum() / max(len(pos_inds), 1)), heatmap[None])

    def loss(self, gt_bboxes_3d, gt_labels_3d, pred_dicts, **kwargs):
        """ 综合计算三种 Loss """
        labels, label_weights, bbox_targets, bbox_weights, num_pos, matched_ious, heatmap = \
            self.get_targets(gt_bboxes_3d, gt_labels_3d, pred_dicts)
        
        loss_dict = dict()
        loss_all = 0

        # 1. Heatmap Loss (监督初始选择)
        # clip_sigmoid：先用 Sigmoid 把原始输出映射到0-1之间，再用 clip 把值限制在极小的范围（如 0.001-0.999）
        # loss_heatmap： 它会给“难学的点”加权。如果一个像素是背景且模型也认为是背景，Loss 很小。如果这里有一辆车，但模型完全没看出来，Loss 会变得巨大
        # heatmap.eq(1).sum()：统计全图中共有多少个物体的中心点，通过这个除法，无论场景里有 1 辆车还是 100 辆车，对模型参数修改的幅度都是公平的
        loss_heatmap = self.loss_heatmap(
            clip_sigmoid(pred_dicts["dense_heatmap"]), heatmap,
        ).sum() / max(heatmap.eq(1).float().sum().item(), 1)
        # 给热力图损失乘一个系数，平衡不同任务的重要性。如果模型光顾着画准圆圈（Heatmap）而不顾框的尺寸（BBox），我们就调低这个权重。
        loss_dict["loss_heatmap"] = loss_heatmap.item() * self.loss_heatmap_weight
        loss_all += loss_heatmap * self.loss_heatmap_weight

        # 2. Classification Loss (Query 分类)
        # 把 (Batch, 200) 形状的张量拉成一个长长的 (Batch * 200) 的向量
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        # 调整预测分数形状：原本的维度是 (Batch, 10, 200)，通过 permute 换成 (Batch, 200, 10)，再展平 cls_score 的每一行就是一个 Query 对 10 个类别的得分
        cls_score = pred_dicts["heatmap"].permute(0, 2, 1).reshape(-1, self.num_classes)
        # 根据 labels（每个 Query 的正确类别 ID），生成一个除了对应类别是 1、其他地方全是 0 的向量。
        one_hot_targets = torch.zeros(*list(labels.shape), self.num_classes+1, device=labels.device).scatter_(-1, labels.unsqueeze(-1).long(), 1.0)[..., :-1]
        # loss_cls 通常使用的是 Focal Loss。它会严厉惩罚那些“指鹿为马”的行为。/ max(num_pos, 1)：除以正样本（真正有车的 Query）的数量。这确保了 Loss 的量级与场景中物体的多少无关。
        loss_cls = self.loss_cls(cls_score, one_hot_targets, label_weights).sum() / max(num_pos, 1)

        # 3. Bounding Box Regression Loss (L1)
        # 拼装预测结果：这行代码按照 HEAD_ORDER（通常是 ['center', 'height', 'dim', 'rot', 'vel']）的顺序，把这些参数像接火车一样拼成一个长长的向量
        preds = torch.cat([pred_dicts[head_name] for head_name in self.model_cfg.SEPARATE_HEAD_CFG.HEAD_ORDER], dim=1).permute(0, 2, 1)
        # 设置参数权重：你会发现前 8 个参数（位置、尺寸、角度）权重是 1.0，而最后两个速度参数 (v_x, v_y) 权重只有 0.2。
        # 意义：这告诉模型：“先把框画准，速度预测得稍微差点没关系
        code_weights = self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['code_weights']
        # 结合样本开关 (reg_weights)：负样本（背景）：产生的任何误差都会乘以 0，直接消失。正样本（物体）：保留误差，并根据 code_weights 调整不同属性的优先级。
        reg_weights = bbox_weights * bbox_weights.new_tensor(code_weights)
        # 计算 L1 Loss 并归一化：通常是 SmoothL1Loss 或 L1Loss。它直接计算预测值与目标值之间的物理距离，归一化：同样除以正样本数量 num_pos。
        loss_bbox = (self.loss_bbox(preds, bbox_targets) * reg_weights).sum() / max(num_pos, 1)
        
        loss_dict["loss_cls"] = loss_cls.item() * self.loss_cls_weight
        loss_dict["loss_bbox"] = loss_bbox.item() * self.loss_bbox_weight
        loss_all = loss_all + loss_cls * self.loss_cls_weight + loss_bbox * self.loss_bbox_weight

        # 4. 可选的 IoU 辅助损失 (用于分数修正)
        if "iou" in pred_dicts.keys():
            # 如果你的框画得很烂（实际 IoU=0.2），但你却自认为画得很好（预测 IoU=0.9），那么这个 Loss 就会狠狠地惩罚模型
            layer_iou_loss = loss_utils.calculate_iou_loss_transfusionhead(...)
            loss_all += (layer_iou_loss * self.loss_iou_rescore_weight)
            loss_dict[f"loss_iou"] = layer_iou_loss.item() * self.loss_iou_rescore_weight

        return loss_all, loss_dict

    def encode_bbox(self, bboxes):
        """ 将物理 Box 编码为神经网络回归目标 (Center 偏移, 尺寸 Log, 角度 Sin/Cos) """
        targets = torch.zeros([bboxes.shape[0], 10]).to(bboxes.device)
        targets[:, 0] = (bboxes[:, 0] - self.point_cloud_range[0]) / (self.feature_map_stride * self.voxel_size[0])
        targets[:, 1] = (bboxes[:, 1] - self.point_cloud_range[1]) / (self.feature_map_stride * self.voxel_size[1])
        targets[:, 3:6] = bboxes[:, 3:6].log() # 尺寸取对数
        targets[:, 2] = bboxes[:, 2] + 0.5 * bboxes[:, 5] # 调整 Z 轴中心到几何中心
        targets[:, 6] = torch.sin(bboxes[:, 6])
        targets[:, 7] = torch.cos(bboxes[:, 6])
        targets[:, 8:10] = bboxes[:, 7:] # 速度直接传递
        return targets

    def decode_bbox(self, heatmap, rot, dim, center, height, vel, filter=False):
        """ 将神经网络预测值解码回 3D 物理 Box 参数 """
        post_process_cfg = self.model_cfg.POST_PROCESSING
        final_preds = heatmap.max(1, keepdims=False).indices
        final_scores = heatmap.max(1, keepdims=False).values

        # 反编码中心坐标
        center[:, 0, :] = center[:, 0, :] * self.feature_map_stride * self.voxel_size[0] + self.point_cloud_range[0]
        center[:, 1, :] = center[:, 1, :] * self.feature_map_stride * self.voxel_size[1] + self.point_cloud_range[1]
        
        # 反对数还原尺寸 [w, l, h]
        dim = dim.exp()
        # 还原底部高度
        height = height - dim[:, 2:3, :] * 0.5 
        # 还原弧度角
        rot = torch.atan2(rot[:, 0:1, :], rot[:, 1:2, :])

        if vel is None:
            final_box_preds = torch.cat([center, height, dim, rot], dim=1).permute(0, 2, 1)
        else:
            final_box_preds = torch.cat([center, height, dim, rot, vel], dim=1).permute(0, 2, 1)

        # 整理成字典返回
        predictions_dicts = []
        for i in range(heatmap.shape[0]):
            predictions_dicts.append({
                'pred_boxes': final_box_preds[i],
                'pred_scores': final_scores[i],
                'pred_labels': final_preds[i]
            })

        if filter is False: return predictions_dicts

        # 如果开启过滤，则移除范围外或低分框
        # ...（此处包含 score_thresh 掩码和 post_center_range 边界判断逻辑）...
        return predictions_dicts

    def get_bboxes(self, preds_dicts):
        """ 推理阶段入口：集成 IoU 分数修正与多任务 NMS """
        batch_size = preds_dicts["heatmap"].shape[0]
        batch_score = preds_dicts["heatmap"].sigmoid()
        
        # 核心融合公式：综合 Query 分类得分与初始热力图得分
        one_hot = F.one_hot(self.query_labels, num_classes=self.num_classes).permute(0, 2, 1)
        batch_score = batch_score * preds_dicts["query_heatmap_score"] * one_hot
        # 从数字到几何
        ret_dict = self.decode_bbox(batch_score, preds_dicts["rot"], preds_dicts["dim"],
                                    preds_dicts["center"], preds_dicts["height"], 
                                    preds_dicts.get("vel", None), filter=True)

        # 定义各个任务组 (nuScenes/Waymo)
        if self.dataset_name == "nuScenes":
            self.tasks = [...] # 此处包含 10 类物体的分组半径
        
        new_ret_dict = []
        for i in range(batch_size):
            boxes3d, scores, labels, cmask = ret_dict[i].values()
            
            # --- IoU Rescoring (重要性能增强) ---
            if self.model_cfg.POST_PROCESSING.get('USE_IOU_TO_RECTIFY_SCORE', False):
                pred_iou = torch.clamp((preds_dicts['iou'][i] + 1) * 0.5, 0, 1.0)[cmask]
                alpha = self.model_cfg.POST_PROCESSING.IOU_RECTIFIER[labels]
                # 公式：Score = Score^(1-a) * IoU^a
                scores = torch.pow(scores, 1 - alpha) * torch.pow(pred_iou, alpha)
            
            # 分任务进行基于物理半径的圆周 NMS (Circular NMS)
            # ...（此处执行各 task 的 NMS 逻辑并生成最终结果）...
            new_ret_dict.append(dict(pred_boxes=boxes3d[keep], pred_scores=scores[keep], pred_labels=labels[keep]+1))

        return new_ret_dict