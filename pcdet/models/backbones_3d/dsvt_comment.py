import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .dsvt_input_layer import DSVTInputLayer
from ..model_utils.tensorrt_utils.trtwrapper import TRTWrapper

class DSVT(nn.Module):
    '''
    动态稀疏体素 Transformer 主干网络 (Backbone)
    作用：接收 VFE 后的体素特征，通过多阶段 Transformer 提取高维时空特征。
    '''
    def __init__(self, model_cfg, **kwargs):
        super().__init__()

        self.model_cfg = model_cfg
        # 1. 初始化输入层：负责将 VFE 输出转换为 DSVT 的集合(Set)格式，包括窗口切分和位置编码计算
        self.input_layer = DSVTInputLayer(self.model_cfg.INPUT_LAYER)
        
        # 从配置中读取核心参数
        block_name = self.model_cfg.block_name           # Block 类型 (通常为 DSVTBlock)
        set_info = self.model_cfg.set_info               # 每个 stage 的 [set_size, block_num]
        d_model = self.model_cfg.d_model                 # 输入通道维度
        nhead = self.model_cfg.nhead                     # 注意力头数
        dim_feedforward = self.model_cfg.dim_feedforward # FFN 中间层维度
        dropout = self.model_cfg.dropout
        activation = self.model_cfg.activation
        self.reduction_type = self.model_cfg.get('reduction_type', 'attention')
        
        # 是否开启梯度检查点 (Checkpoint) 以节省显存（时间换空间）
        self.use_torch_ckpt = self.model_cfg.get('ues_checkpoint', False)
 
        # 2. 循环构建每一个 Stage (每个 Stage 包含多个 Transformer Block)
        stage_num = len(block_name)
        for stage_id in range(stage_num):
            num_blocks_this_stage = set_info[stage_id][-1]
            dmodel_this_stage = d_model[stage_id]
            dfeed_this_stage = dim_feedforward[stage_id]
            num_head_this_stage = nhead[stage_id]
            block_name_this_stage = block_name[stage_id]
            
            block_module = _get_block_module(block_name_this_stage)
            block_list = []
            norm_list = []
            
            # 为当前 Stage 构建 Block 序列和对应的层归一化 (LayerNorm)
            for i in range(num_blocks_this_stage):
                block_list.append(
                    block_module(dmodel_this_stage, num_head_this_stage, dfeed_this_stage,
                                 dropout, activation, batch_first=True)
                )
                norm_list.append(nn.LayerNorm(dmodel_this_stage))
            
            # 动态注册 Stage 模块和残差 Norm 层
            self.__setattr__(f'stage_{stage_id}', nn.ModuleList(block_list))
            self.__setattr__(f'residual_norm_stage_{stage_id}', nn.ModuleList(norm_list))

            # 3. 构建下采样层 (Reduction)，用于 Stage 之间减小体素分辨率并增加特征维度
            if stage_id < stage_num - 1:
                downsample_window = self.model_cfg.INPUT_LAYER.downsample_stride[stage_id]
                dmodel_next_stage = d_model[stage_id + 1]
                pool_volume = torch.IntTensor(downsample_window).prod().item()
                
                # 根据配置选择降采样类型：线性变换、最大池化或注意力机制
                if self.reduction_type == 'linear':
                    cat_feat_dim = dmodel_this_stage * pool_volume
                    self.__setattr__(f'stage_{stage_id}_reduction', Stage_Reduction_Block(cat_feat_dim, dmodel_next_stage))
                elif self.reduction_type == 'maxpool':
                    self.__setattr__(f'stage_{stage_id}_reduction', torch.nn.MaxPool1d(pool_volume))
                elif self.reduction_type == 'attention':
                    self.__setattr__(f'stage_{stage_id}_reduction', Stage_ReductionAtt_Block(dmodel_this_stage, pool_volume))
                else:
                    raise NotImplementedError

        # 初始化参数
        self.num_shifts = [2] * stage_num # 每一层通常包含两次 Shift (X-axis 和 Y-axis)
        self.output_shape = self.output_shape = self.model_cfg.output_shape
        self.stage_num = stage_num
        self.set_info = set_info
        self.num_point_features = self.model_cfg.conv_out_channel
        self._reset_parameters()

    def forward(self, batch_dict):
        # 1. 输入层处理：完成体素分组、索引计算和位置编码生成
        voxel_info = self.input_layer(batch_dict)

        voxel_feat = voxel_info['voxel_feats_stage0']
        # 提取各个 Stage、各个 Block 对应的索引、掩码和位置编码
        set_voxel_inds_list = [[voxel_info[f'set_voxel_inds_stage{s}_shift{i}'] for i in range(self.num_shifts[s])] for s in range(self.stage_num)]
        set_voxel_masks_list = [[voxel_info[f'set_voxel_mask_stage{s}_shift{i}'] for i in range(self.num_shifts[s])] for s in range(self.stage_num)]
        pos_embed_list = [[[voxel_info[f'pos_embed_stage{s}_block{b}_shift{i}'] for i in range(self.num_shifts[s])] for b in range(self.set_info[s][1])] for s in range(self.stage_num)]
        
        # 下采样相关的辅助数据（索引映射等）
        pooling_mapping_index = [voxel_info[f'pooling_mapping_index_stage{s+1}'] for s in range(self.stage_num - 1)]
        pooling_index_in_pool = [voxel_info[f'pooling_index_in_pool_stage{s+1}'] for s in range(self.stage_num - 1)]
        pooling_preholder_feats = [voxel_info[f'pooling_preholder_feats_stage{s+1}'] for s in range(self.stage_num - 1)]

        output = voxel_feat
        block_id = 0
        # 2. 核心特征提取循环
        for stage_id in range(self.stage_num):
            block_layers = self.__getattr__(f'stage_{stage_id}')
            residual_norm_layers = self.__getattr__(f'residual_norm_stage_{stage_id}')
            
            for i in range(len(block_layers)):
                block = block_layers[i]
                residual = output.clone()
                
                # 执行 Transformer 计算 (可以选择是否开启 checkpoint 模式)
                if not self.use_torch_ckpt:
                    output = block(output, set_voxel_inds_list[stage_id], set_voxel_masks_list[stage_id], pos_embed_list[stage_id][i], block_id=block_id)
                else:
                    output = checkpoint(block, output, set_voxel_inds_list[stage_id], set_voxel_masks_list[stage_id], pos_embed_list[stage_id][i], block_id)
                
                # 残差连接 + 层归一化
                output = residual_norm_layers[i](output + residual)
                block_id += 1
            
            # 3. Stage 结束后的降采样处理
            if stage_id < self.stage_num - 1:
                prepool_features = pooling_preholder_feats[stage_id].type_as(output)
                pooled_voxel_num = prepool_features.shape[0]
                pool_volume = prepool_features.shape[1]
                
                # 使用索引映射将分散的体素特征重新排列到池化张量中
                prepool_features[pooling_mapping_index[stage_id], pooling_index_in_pool[stage_id]] = output
                prepool_features = prepool_features.view(prepool_features.shape[0], -1)
                
                # 执行降采样计算
                if self.reduction_type == 'linear':
                    output = self.__getattr__(f'stage_{stage_id}_reduction')(prepool_features)
                elif self.reduction_type == 'maxpool':
                    prepool_features = prepool_features.view(pooled_voxel_num, pool_volume, -1).permute(0, 2, 1)
                    output = self.__getattr__(f'stage_{stage_id}_reduction')(prepool_features).squeeze(-1)
                elif self.reduction_type == 'attention':
                    prepool_features = prepool_features.view(pooled_voxel_num, pool_volume, -1).permute(0, 2, 1)
                    key_padding_mask = torch.zeros((pooled_voxel_num, pool_volume)).to(prepool_features.device).int()
                    output = self.__getattr__(f'stage_{stage_id}_reduction')(prepool_features, key_padding_mask)
                else:
                    raise NotImplementedError

        # 将结果返回给下一层模块
        batch_dict['pillar_features'] = batch_dict['voxel_features'] = output
        batch_dict['voxel_coords'] = voxel_info[f'voxel_coors_stage{self.stage_num - 1}']
        return batch_dict

    def _reset_parameters(self):
        # 采用 Xavier 均匀分布初始化权重
        for name, p in self.named_parameters():
            if p.dim() > 1 and 'scaler' not in name:
                nn.init.xavier_uniform_(p)


class DSVTBlock(nn.Module):
    '''
    由两个 Encoder 层组成，分别对应两次不同的窗口切分 (Shift)。
    例如：第一层看 X 轴方向的长条，第二层看 Y 轴方向的长条。
    '''
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", batch_first=True):
        super().__init__()
        # 创建两层编码器
        encoder_1 = DSVT_EncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first)
        encoder_2 = DSVT_EncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first)
        self.encoder_list = nn.ModuleList([encoder_1, encoder_2])

    def forward(self, src, set_voxel_inds_list, set_voxel_masks_list, pos_embed_list, block_id):
        num_shifts = 2
        output = src
        for i in range(num_shifts):
            set_id = i
            # block_id % 2 用于交替切分策略，实现感受野在 X/Y 轴间的交替扩张
            shift_id = block_id % 2 
            pos_embed_id = i
            set_voxel_inds = set_voxel_inds_list[shift_id][set_id]
            set_voxel_masks = set_voxel_masks_list[shift_id][set_id]
            pos_embed = pos_embed_list[pos_embed_id]
            
            layer = self.encoder_list[i]
            # 依次通过各个层
            output = layer(output, set_voxel_inds, set_voxel_masks, pos_embed)

        return output


class DSVT_EncoderLayer(nn.Module):
    '''
    标准 Transformer 编码器结构的封装，核心在于 SetAttention。
    '''
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", batch_first=True, mlp_dropout=0):
        super().__init__()
        # 局部区域注意力模块
        self.win_attn = SetAttention(d_model, nhead, dropout, dim_feedforward, activation, batch_first, mlp_dropout)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, src, set_voxel_inds, set_voxel_masks, pos=None, onnx_export=False):
        identity = src
        # 进行注意力计算
        src = self.win_attn(src, pos, set_voxel_masks, set_voxel_inds, onnx_export)
        # 残差连接
        src = src + identity
        src = self.norm(src)
        return src

class SetAttention(nn.Module):
    '''
    核心：在划分好的集合(Set)内部进行注意力计算。
    '''
    def __init__(self, d_model, nhead, dropout, dim_feedforward=2048, activation="relu", batch_first=True, mlp_dropout=0):
        super().__init__()
        self.nhead = nhead
        # 初始化多头注意力 (MHSA)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)

        # 构建前馈网络 (FFN)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(mlp_dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.d_model = d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Identity()
        self.dropout2 = nn.Identity()

        self.activation = _get_activation_fn(activation)

    def forward(self, src, pos=None, key_padding_mask=None, voxel_inds=None, onnx_export=False):
        # 1. 采集特征：从全局体素中提取出属于各个 Set 的体素特征
        # Shape: (N, C) -> (set_num, set_size, C)
        set_features = src[voxel_inds]
        
        # 2. 处理位置编码
        if pos is not None:
            set_pos = pos[voxel_inds]
            query = set_features + set_pos  # Q 和 K 注入位置信息
            key = set_features + set_pos
            value = set_features            # V 保持语义纯净
        else:
            query = key = value = set_features

        # 3. 执行 MHSA 计算
        if key_padding_mask is not None:
            src2 = self.self_attn(query, key, value, key_padding_mask)[0]
        else:
            src2 = self.self_attn(query, key, value)[0]

        # 4. 特征放回：将计算完的 Set 特征散射(Scatter)回全局体素空间 (N, C)
        flatten_inds = voxel_inds.reshape(-1)
        if onnx_export:
            # ONNX 模式：针对 TensorRT 优化，使用简单的索引赋值
            src2_placeholder = torch.zeros_like(src).to(src2.dtype)
            src2_placeholder[flatten_inds] = src2.reshape(-1, self.d_model)
            src2 = src2_placeholder
        else:
            # 训练模式：使用 torch.unique 处理多窗口重叠时的索引映射
            unique_flatten_inds, inverse = torch.unique(flatten_inds, return_inverse=True)
            perm = torch.arange(inverse.size(0), dtype=inverse.dtype, device=inverse.device)
            inverse, perm = inverse.flip([0]), perm.flip([0])
            perm = inverse.new_empty(unique_flatten_inds.size(0)).scatter_(0, inverse, perm)
            src2 = src2.reshape(-1, self.d_model)[perm]

        # 5. 子层 1：残差连接 + 层归一化
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # 6. 子层 2：FFN 计算 + 残差连接 + 层归一化
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src

# --- 下采样模块定义 ---

class Stage_Reduction_Block(nn.Module):
    ''' 基于线性层的特征聚合模块 '''
    def __init__(self, input_channel, output_channel):
        super().__init__()
        self.linear1 = nn.Linear(input_channel, output_channel, bias=False)
        self.norm = nn.LayerNorm(output_channel)

    def forward(self, x):
        return self.norm(self.linear1(x))

class Stage_ReductionAtt_Block(nn.Module):
    ''' 基于注意力机制的特征聚合模块 (效果通常比池化好) '''
    def __init__(self, input_channel, pool_volume):
        super().__init__()
        self.pool_volume = pool_volume
        # 使用 MaxPool 作为 Query
        self.query_func = torch.nn.MaxPool1d(pool_volume)
        self.norm = nn.LayerNorm(input_channel)
        self.self_attn = nn.MultiheadAttention(input_channel, 8, batch_first=True)
        # 学习位置编码参数
        self.pos_embedding = nn.Parameter(torch.randn(pool_volume, input_channel))
        nn.init.normal_(self.pos_embedding, std=.01)

    def forward(self, x, key_padding_mask):
        # x: [voxel_num, c_dim, pool_volume]
        src = self.query_func(x).permute(0, 2, 1)  # 压缩为 Query
        key = value = x.permute(0, 2, 1)
        # 注入局部相对位置编码
        key = key + self.pos_embedding.unsqueeze(0).repeat(src.shape[0], 1, 1)
        query = src.clone()
        output = self.self_attn(query, key, value, key_padding_mask)[0]
        return self.norm(output + src).squeeze(1)

# --- 工具函数定义 ---

def _get_activation_fn(activation):
    if activation == "relu": return torch.nn.functional.relu
    if activation == "gelu": return torch.nn.functional.gelu
    if activation == "glu": return torch.nn.functional.glu
    raise RuntimeError(F"不支持激活函数: {activation}.")

def _get_block_module(name):
    if name == "DSVTBlock": return DSVTBlock
    raise RuntimeError(F"Block 模块 {name} 不存在.")

# --- 推理优化部分 (TensorRT Engine 封装) ---

class DSVT_TrtEngine(nn.Module):
    ''' 用于加载已编译好的 TensorRT 模型，加速边缘端推理 '''
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.input_layer = DSVTInputLayer(self.model_cfg.INPUT_LAYER)
        
        # 定义 TRT 模型的输入输出节点名称
        input_names = [
            'src', 'set_voxel_inds_tensor_shift_0', 'set_voxel_inds_tensor_shift_1', 
            'set_voxel_masks_tensor_shift_0', 'set_voxel_masks_tensor_shift_1', 'pos_embed_tensor'
        ]
        output_names = ["output"]
        trt_path = self.model_cfg.trt_engine
        # 初始化 TRT 包装器
        self.allptransblockstrt = TRTWrapper(trt_path, input_names, output_names)
        
        self.num_shifts = [2] * len(self.model_cfg.block_name)
        self.stage_num = len(self.model_cfg.block_name)

    def forward(self, batch_dict):
        # 输入层处理依然在 PyTorch 中完成
        voxel_info = self.input_layer(batch_dict)
        output = voxel_info['voxel_feats_stage0']
        
        # 构造输入张量字典送入 TRT 引擎
        inputs_dict = dict(
            src=output,
            set_voxel_inds_tensor_shift_0=voxel_info['set_voxel_inds_stage0_shift0'].int(),
            set_voxel_inds_tensor_shift_1=voxel_info['set_voxel_inds_stage0_shift1'].int(),
            set_voxel_masks_tensor_shift_0=voxel_info['set_voxel_mask_stage0_shift0'],
            set_voxel_masks_tensor_shift_1=voxel_info['set_voxel_mask_stage0_shift1'],
            # 将多块位置编码堆叠
            pos_embed_tensor=torch.stack([torch.stack([voxel_info[f'pos_embed_stage0_block{b}_shift{i}'] for i in range(2)], dim=0) for b in range(self.model_cfg.set_info[0][1])], dim=0),
        )
        
        # 调用 TensorRT 推理
        output = self.allptransblockstrt(inputs_dict)["output"]

        batch_dict['pillar_features'] = batch_dict['voxel_features'] = output
        return batch_dict