# 导入 PyTorch 的梯度检查点工具，用于节省显存（虽然此代码中暂未直接调用 checkpoint 函数）
from torch.utils.checkpoint import checkpoint 
# 导入 OpenPCDet 的 3D 检测器模板基类
from .detector3d_template import Detector3DTemplate

# 定义 TransFusion 类，继承自 3D 检测器模板
class TransFusion(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        # 调用父类的初始化函数，处理配置、类别数和数据集元数据
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        
        # build_networks 是在父类中定义的方法
        # 它会根据配置文件（YAML）中的模块名称（如 DynPillarVFE, DSVT 等）
        # 依次实例化这些模块，并返回一个有序的列表：self.module_list
        self.module_list = self.build_networks()

    def forward(self, batch_dict):
        """
        前向传播函数
        batch_dict: 一个字典，包含了当前 Batch 的所有数据（点云、标签、甚至中间特征）
        """
        # 核心逻辑：按顺序遍历模块列表（VFE -> Backbone3D -> MapToBEV -> Backbone2D -> Head）
        # 每个模块处理完 batch_dict 后，都会将结果再存入 batch_dict 并传递给下一个模块
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # 根据当前模式（训练或推理）走不同的分支
        if self.training:
            # 如果是训练模式，计算损失
            loss, tb_dict, disp_dict = self.get_training_loss(batch_dict)

            ret_dict = {
                'loss': loss # 优化器最终只认这个 loss 标量
            }
            # tb_dict 用于 Tensorboard 可视化，disp_dict 用于 tqdm 进度条显示
            return ret_dict, tb_dict, disp_dict
        else:
            # 如果是测试/推理模式，进行后处理（如 NMS 过滤、坐标转换等）
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self, batch_dict):
        """
        计算并整合训练损失
        """
        disp_dict = {} # 用于存储要在终端显示的监控指标

        # 在 TransFusion 中，Loss 通常在最后一个模块（TransFusionHead）中计算并存入了 batch_dict
        # 这里将其提取出来。tb_dict 是 Head 传出来的各分项 Loss 字典
        loss_trans, tb_dict = batch_dict['loss'], batch_dict['tb_dict']
        
        # 重新组织 Tensorboard 字典，将总损失存为 'loss_trans'
        tb_dict = {
            'loss_trans': loss_trans.item(),
            **tb_dict # 解包合并 Head 传出来的其他 Loss（如 heatmap_loss, box_loss）
        }

        loss = loss_trans # 最终的总 Loss
        return loss, tb_dict, disp_dict

    def post_processing(self, batch_dict):
        """
        模型推理后的数据处理
        """
        # 获取 YAML 配置中的后处理参数
        post_process_cfg = self.model_cfg.POST_PROCESSING
        batch_size = batch_dict['batch_size']
        
        # Head 模块生成的预测框（通常包含 pred_boxes, pred_scores, pred_labels）
        final_pred_dict = batch_dict['final_box_dicts']
        recall_dict = {} # 用于存储召回率统计信息
        
        # 遍历 Batch 中的每一帧数据
        for index in range(batch_size):
            pred_boxes = final_pred_dict[index]['pred_boxes']

            # 计算召回率（Recall）记录，用于评估模型找回物体的能力
            # 会对比预测框和真值框（GT），根据设定的阈值列表（如 0.3, 0.5, 0.7）统计
            recall_dict = self.generate_recall_record(
                box_preds=pred_boxes,
                recall_dict=recall_dict, batch_index=index, data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST
            )

        return final_pred_dict, recall_dict