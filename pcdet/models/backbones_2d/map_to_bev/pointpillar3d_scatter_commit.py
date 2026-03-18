import torch
import torch.nn as nn

class PointPillarScatter3d(nn.Module):
    def __init__(self, model_cfg, grid_size, **kwargs):
        super().__init__()
        
        self.model_cfg = model_cfg
        # 从配置中获取网格的总尺寸 [X, Y, Z]。对于 PointPillars 通常 Z=1
        self.nx, self.ny, self.nz = self.model_cfg.INPUT_SHAPE 
        # 最终输出的 BEV 特征通道数
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES
        # 计算在堆叠 Z 轴之前的基础通道数（如果 Z > 1，则会将 Z 维度的特征合并到通道维度）
        self.num_bev_features_before_compression = self.model_cfg.NUM_BEV_FEATURES // self.nz

    def forward(self, batch_dict, **kwargs):
        # 从字典中取出特征 (N, C) 和对应的坐标 (N, 4) -> [batch_idx, z, y, x]
        pillar_features, coords = batch_dict['pillar_features'], batch_dict['voxel_coords']
        
        batch_spatial_features = []
        batch_size = coords[:, 0].max().int().item() + 1 # 获取当前 Batch 的大小

        # 遍历 Batch 中的每一帧数据
        for batch_idx in range(batch_size):
            # 1. 创建一个全零的“画布”，形状为 [通道数, 平面总像素点数]
            # 这里的平面总数是 Z * Y * X，准备将所有维度的体素拉平存放
            spatial_feature = torch.zeros(
                self.num_bev_features_before_compression,
                self.nz * self.nx * self.ny,
                dtype=pillar_features.dtype,
                device=pillar_features.device)

            # 2. 提取属于当前这一帧（Batch）的掩码
            batch_mask = coords[:, 0] == batch_idx
            this_coords = coords[batch_mask, :]
            
            # 3. 核心坐标转换：将 3D 坐标 (z, y, x) 映射为 1D 索引
            # 公式类似：Index = z * (Y*X) + y * X + x
            indices = this_coords[:, 1] * self.ny * self.nx + this_coords[:, 2] * self.nx + this_coords[:, 3]
            indices = indices.type(torch.long)
            
            # 4. 提取当前帧的特征并转置，方便填充到画布
            pillars = pillar_features[batch_mask, :] # (num_pillars, C)
            pillars = pillars.t()                    # (C, num_pillars)
            
            # 5. 散射 (Scatter)：将特征按照索引填入画布的对应位置
            spatial_feature[:, indices] = pillars
            batch_spatial_features.append(spatial_feature)

        # 6. 将整个 Batch 的特征图堆叠起来 (Batch, C, Z*Y*X)
        batch_spatial_features = torch.stack(batch_spatial_features, 0)
        
        # 7. 重塑形状 (Reshape)：将拉平的特征还原为标准的 4D 张量 [B, C_total, H, W]
        # 注意：这里的 ny 对应 H，nx 对应 W。如果 nz > 1，特征会堆叠到通道维
        batch_spatial_features = batch_spatial_features.view(
            batch_size, 
            self.num_bev_features_before_compression * self.nz, 
            self.ny, 
            self.nx
        )
        
        # 将生成的规则特征图存入字典，交给后续的 2D Backbone 处理
        batch_dict['spatial_features'] = batch_spatial_features
        return batch_dict