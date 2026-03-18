import torch
from torch import nn
from math import ceil

from pcdet.models.model_utils.dsvt_utils import (
    get_window_coors, 
    get_inner_win_inds_cuda, 
    get_pooling_index, 
    get_continous_inds
)
from pcdet.models.model_utils.dsvt_utils import PositionEmbeddingLearned

class DSVTInputLayer(nn.Module):
    ''' 
    DSVT 输入层：将 VFE 处理后的散乱体素转换为 Transformer 可接受的格式。
    主要任务：
    1. 窗口划分 (Window Partition): 将体素划分到不重叠的 3D 窗口中。
    2. 集合划分 (Set Partition): 在每个窗口内生成大小相等的局部集合（Sets）。
    3. 预计算下采样信息: 计算不同 Stage 之间的池化映射索引。
    4. 预计算位置编码: 生成每个体素在局部空间的位置向量。
    '''
    def __init__(self, model_cfg):
        super().__init__()
        
        # --- 1. 配置加载与参数初始化 ---
        self.model_cfg = model_cfg 
        self.sparse_shape = self.model_cfg.sparse_shape        # 全局空间形状 [360, 360, 1]
        self.window_shape = self.model_cfg.window_shape        # 注意力窗口形状 [30, 30, 1]
        self.downsample_stride = self.model_cfg.downsample_stride
        self.d_model = self.model_cfg.d_model                  # 特征维度 [128]
        self.set_info = self.model_cfg.set_info                # 集合信息 [[90, 4]] -> [Set大小, Block数]
        self.stage_num = len(self.d_model)

        # 处理混合窗口 (Hybrid Window): 允许不同 Block 使用不同倍率的感受野
        self.hybrid_factor = self.model_cfg.hybrid_factor
        self.window_shape = [[self.window_shape[s_id], [self.window_shape[s_id][coord_id] * self.hybrid_factor[coord_id] \
                                                for coord_id in range(3)]] for s_id in range(self.stage_num)]
        
        self.shift_list = self.model_cfg.shifts_list           # 移动窗口偏移量
        self.normalize_pos = self.model_cfg.normalize_pos      # 是否归一化位置坐标
        self.num_shifts = [2,] * len(self.window_shape)        # 默认双 Shift (通常为 X 轴和 Y 轴偏移)

        # --- 2. 空间形状预计算 ---
        self.sparse_shape_list = [self.sparse_shape]
        for ds_stride in self.downsample_stride:
            # 根据步长计算每一阶段下采样后的空间尺寸
            last_sparse_shape = self.sparse_shape_list[-1]
            self.sparse_shape_list.append((
                ceil(last_sparse_shape[0]/ds_stride[0]), 
                ceil(last_sparse_shape[1]/ds_stride[1]), 
                ceil(last_sparse_shape[2]/ds_stride[2])
            ))
        
        # --- 3. 初始化可学习位置编码层 ---
        self.posembed_layers = nn.ModuleList()
        for i in range(len(self.set_info)):
            # 根据 Z 轴厚度判断是 2D(Pillar, dim=2) 还是 3D(Voxel, dim=3)
            input_dim = 3 if self.sparse_shape_list[i][-1] > 1 else 2
            stage_posembed_layers = nn.ModuleList()
            for j in range(self.set_info[i][1]): # 遍历 Block
                block_posembed_layers = nn.ModuleList()
                for s in range(self.num_shifts[i]): # 遍历 Shift
                    block_posembed_layers.append(PositionEmbeddingLearned(input_dim, self.d_model[i]))
                stage_posembed_layers.append(block_posembed_layers)
            self.posembed_layers.append(stage_posembed_layers)
       
    def forward(self, batch_dict):
        # 接收 VFE 输出的体素特征 (N, C) 和 坐标 (N, 4)
        voxel_feats = batch_dict['voxel_features']
        voxel_coors = batch_dict['voxel_coords'].long()

        voxel_info = {}
        voxel_info['voxel_feats_stage0'] = voxel_feats.clone()
        voxel_info['voxel_coors_stage0'] = voxel_coors.clone()
        
        # 逐 Stage 循环处理 (你的配置中 stage_num=1)
        for stage_id in range(self.stage_num):
            # A. 窗口划分：计算每个体素落在哪个 Window 里
            voxel_info = self.window_partition(voxel_info, stage_id)
            
            # B. 集合生成：在 Window 内部再次划分成固定大小的 Set (核心加速逻辑)
            voxel_info = self.get_set(voxel_info, stage_id)
            
            # C. 遍历 Block 生成每个 Shift 状态下的位置编码
            for block_id in range(self.set_info[stage_id][1]):
                for shift_id in range(self.num_shifts[stage_id]):
                    voxel_info[f'pos_embed_stage{stage_id}_block{block_id}_shift{shift_id}'] = \
                    self.get_pos_embed(voxel_info[f'coors_in_win_stage{stage_id}_shift{shift_id}'], stage_id, block_id, shift_id)
            
            # D. 下采样预处理：如果存在下一阶段，计算池化所需的索引映射
            if stage_id < self.stage_num - 1:
                voxel_info = self.subm_pooling(voxel_info, stage_id)
        
        return voxel_info
    
    @torch.no_grad()
    def subm_pooling(self, voxel_info, stage_id):
        ''' 计算池化操作所需的索引映射 (Stage 间) '''
        cur_stage_downsample = self.downsample_stride[stage_id]
        # 获取池化后的索引和体素在池化区域内的相对位置
        batch_win_inds, _, index_in_win, batch_win_coors = get_pooling_index(
            voxel_info[f'voxel_coors_stage{stage_id}'], self.sparse_shape_list[stage_id], cur_stage_downsample)
        
        # 构建从上一层体素到下一层体素的映射表
        unique_batch_win_inds, contiguous_batch_win_inds = torch.unique(batch_win_inds, return_inverse=True)
        voxel_info[f'pooling_mapping_index_stage{stage_id+1}'] = contiguous_batch_win_inds
        
        # 预留空特征张量用于降采样计算 (N_new, Pool_Volume, C)
        placeholder_prepool_feats = voxel_info[f'voxel_feats_stage0'].new_zeros((len(unique_batch_win_inds), 
                    torch.prod(torch.IntTensor(cur_stage_downsample)).item(), self.d_model[stage_id]))
        voxel_info[f'pooling_index_in_pool_stage{stage_id+1}'] = index_in_win
        voxel_info[f'pooling_preholder_feats_stage{stage_id+1}'] = placeholder_prepool_feats

        # 计算聚合后的新坐标 (去重后的窗口坐标)
        unique, inverse = unique_batch_win_inds.clone(), contiguous_batch_win_inds.clone()
        perm = torch.arange(inverse.size(0), dtype=inverse.dtype, device=inverse.device)
        inverse, perm = inverse.flip([0]), perm.flip([0])
        perm = inverse.new_empty(unique.size(0)).scatter_(0, inverse, perm)
        pool_coors = batch_win_coors[perm]

        voxel_info[f'voxel_coors_stage{stage_id+1}'] = pool_coors
        return voxel_info
    
    def get_set(self, voxel_info, stage_id):
        ''' DSVT 核心：在 3D 窗口内部进行集合切分 (处理两个 Shift 状态) '''
        # --- Shift 0 处理 (通常是原始划分) ---
        batch_win_inds_shift0 = voxel_info[f'batch_win_inds_stage{stage_id}_shift0']
        coors_in_win_shift0 = voxel_info[f'coors_in_win_stage{stage_id}_shift0']
        set_voxel_inds_shift0 = self.get_set_single_shift(batch_win_inds_shift0, stage_id, shift_id=0, coors_in_win=coors_in_win_shift0)
        voxel_info[f'set_voxel_inds_stage{stage_id}_shift0'] = set_voxel_inds_shift0  
        
        # 计算注意力掩码 (Mask)：标识哪些位置是 Padding 的无效体素
        prefix_set_voxel_inds_s0 = torch.roll(set_voxel_inds_shift0.clone(), shifts=1, dims=-1)
        prefix_set_voxel_inds_s0[ :, :, 0] = -1
        set_voxel_mask_s0 = (set_voxel_inds_shift0 == prefix_set_voxel_inds_s0)
        voxel_info[f'set_voxel_mask_stage{stage_id}_shift0'] = set_voxel_mask_s0

        # --- Shift 1 处理 (偏移后的划分) ---
        batch_win_inds_shift1 = voxel_info[f'batch_win_inds_stage{stage_id}_shift1']
        coors_in_win_shift1 = voxel_info[f'coors_in_win_stage{stage_id}_shift1']
        set_voxel_inds_shift1 = self.get_set_single_shift(batch_win_inds_shift1, stage_id, shift_id=1, coors_in_win=coors_in_win_shift1)
        voxel_info[f'set_voxel_inds_stage{stage_id}_shift1'] = set_voxel_inds_shift1  
        
        prefix_set_voxel_inds_s1 = torch.roll(set_voxel_inds_shift1.clone(), shifts=1, dims=-1)
        prefix_set_voxel_inds_s1[ :, :, 0] = -1
        set_voxel_mask_s1 = (set_voxel_inds_shift1 == prefix_set_voxel_inds_s1)
        voxel_info[f'set_voxel_mask_stage{stage_id}_shift1'] = set_voxel_mask_s1

        return voxel_info
    
    def get_set_single_shift(self, batch_win_inds, stage_id, shift_id=None, coors_in_win=None):
        ''' 集合切分的具体数学实现：实现窗口内的等长采样 '''
        device = batch_win_inds.device
        voxel_num_set = self.set_info[stage_id][0] # 每个 Set 固定容纳的体素数 (如 90)
        max_voxel = self.window_shape[stage_id][shift_id][0] * \
                    self.window_shape[stage_id][shift_id][1] * \
                    self.window_shape[stage_id][shift_id][2]
        
        # 获取唯一的窗口 ID 并统计每个窗口中的体素数
        contiguous_win_inds = torch.unique(batch_win_inds, return_inverse=True)[1]
        voxelnum_per_win = torch.bincount(contiguous_win_inds)
        win_num = voxelnum_per_win.shape[0]
        
        # 计算每个窗口需要划分为多少个 Set (向上取整)
        setnum_per_win = torch.ceil(voxelnum_per_win / voxel_num_set).long()
        set_win_inds, set_inds_in_win = get_continous_inds(setnum_per_win)
        
        # --- Eq.3 数学逻辑：生成均匀的采样索引，保证每个 Set 大小一致 ---
        offset_idx = set_inds_in_win[:,None].repeat(1, voxel_num_set) * voxel_num_set
        base_idx = torch.arange(0, voxel_num_set, 1, device=device)
        base_select_idx = offset_idx + base_idx
        base_select_idx = base_select_idx * voxelnum_per_win[set_win_inds][:,None]
        base_select_idx = base_select_idx.double() / (setnum_per_win[set_win_inds] * voxel_num_set)[:,None].double()
        base_select_idx = torch.floor(base_select_idx)
        
        select_idx = base_select_idx + set_win_inds.view(-1, 1) * max_voxel
           
        # 获取每个体素在窗口内部的原始索引
        inner_voxel_inds = get_inner_win_inds_cuda(contiguous_win_inds)
        global_voxel_inds = contiguous_win_inds * max_voxel + inner_voxel_inds
        _, order1 = torch.sort(global_voxel_inds)

        # --- Y-axis 排序分区：让 Set 内的体素在空间 Y 轴方向尽可能连续 ---
        global_voxel_inds_sorty = contiguous_win_inds * max_voxel + \
                coors_in_win[:,1] * self.window_shape[stage_id][shift_id][0] * self.window_shape[stage_id][shift_id][2] + \
                coors_in_win[:,2] * self.window_shape[stage_id][shift_id][2] + \
                coors_in_win[:,0]
        _, order2 = torch.sort(global_voxel_inds_sorty)
        inner_voxel_inds_sorty = -torch.ones_like(inner_voxel_inds)
        inner_voxel_inds_sorty.scatter_(dim=0, index=order2, src=inner_voxel_inds[order1])
        voxel_inds_in_batch_sorty = inner_voxel_inds_sorty + max_voxel * contiguous_win_inds
        voxel_inds_padding_sorty = -1 * torch.ones((win_num * max_voxel), dtype=torch.long, device=device)
        voxel_inds_padding_sorty[voxel_inds_in_batch_sorty] = torch.arange(0, voxel_inds_in_batch_sorty.shape[0], dtype=torch.long, device=device)
        set_voxel_inds_sorty = voxel_inds_padding_sorty[select_idx.long()]

        # --- X-axis 排序分区：让 Set 内的体素在空间 X 轴方向尽可能连续 ---
        global_voxel_inds_sortx = contiguous_win_inds * max_voxel + \
                coors_in_win[:,2] * self.window_shape[stage_id][shift_id][1] * self.window_shape[stage_id][shift_id][2] + \
                coors_in_win[:,1] * self.window_shape[stage_id][shift_id][2] + \
                coors_in_win[:,0]
        _, order2 = torch.sort(global_voxel_inds_sortx)
        inner_voxel_inds_sortx = -torch.ones_like(inner_voxel_inds)
        inner_voxel_inds_sortx.scatter_(dim=0,index=order2, src=inner_voxel_inds[order1])
        voxel_inds_in_batch_sortx = inner_voxel_inds_sortx + max_voxel * contiguous_win_inds
        voxel_inds_padding_sortx = -1 * torch.ones((win_num * max_voxel), dtype=torch.long, device=device)
        voxel_inds_padding_sortx[voxel_inds_in_batch_sortx] = torch.arange(0, voxel_inds_in_batch_sortx.shape[0], dtype=torch.long, device=device)
        set_voxel_inds_sortx = voxel_inds_padding_sortx[select_idx.long()]

        # 同时返回 X 方向和 Y 方向的分区索引，增强网络感受野
        all_set_voxel_inds = torch.stack((set_voxel_inds_sorty, set_voxel_inds_sortx), dim=0)
        return all_set_voxel_inds

    @torch.no_grad()
    def window_partition(self, voxel_info, stage_id):
        ''' 调用 CUDA 后端执行快速窗口划分 '''
        for i in range(2): # 计算两个 Shift 状态下的窗口索引
            batch_win_inds, coors_in_win = get_window_coors(
                voxel_info[f'voxel_coors_stage{stage_id}'], 
                self.sparse_shape_list[stage_id], 
                self.window_shape[stage_id][i], 
                i == 1, # 是否为 X 方向切分
                self.shift_list[stage_id][i]
            )
                                            
            voxel_info[f'batch_win_inds_stage{stage_id}_shift{i}'] = batch_win_inds
            voxel_info[f'coors_in_win_stage{stage_id}_shift{i}'] = coors_in_win
        return voxel_info

    def get_pos_embed(self, coors_in_win, stage_id, block_id, shift_id):
        ''' 坐标位置编码注入：将相对窗口坐标转换为高维特征向量 '''
        window_shape = self.window_shape[stage_id][shift_id]
        embed_layer = self.posembed_layers[stage_id][block_id][shift_id]
        
        # 判定空间维度 (2D Pillar 或 3D Voxel)
        if len(window_shape) == 2 or window_shape[-1] == 1:
            ndim = 2
            win_x, win_y = window_shape[:2]
            win_z = 0
        else:
            win_x, win_y, win_z = window_shape
            ndim = 3

        # 将坐标归一化到相对于窗口中心的位置
        z, y, x = coors_in_win[:, 0] - win_z/2, coors_in_win[:, 1] - win_y/2, coors_in_win[:, 2] - win_x/2

        if self.normalize_pos:
            x = x / win_x * 2 * 3.1415 # 映射到 [-pi, pi]
            y = y / win_y * 2 * 3.1415
            z = z / win_z * 2 * 3.1415
        
        location = torch.stack((x, y), dim=-1) if ndim==2 else torch.stack((x, y, z), dim=-1)
        # 通过可学习层提取位置特征
        pos_embed = embed_layer(location)
        return pos_embed