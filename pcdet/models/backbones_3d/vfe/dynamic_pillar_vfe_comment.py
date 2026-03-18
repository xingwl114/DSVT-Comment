import torch
import torch.nn as nn
import torch.nn.functional as F

# 尝试导入 torch_scatter，这是实现动态体素化聚合（如 scatter_mean/max）的核心库
try:
    import torch_scatter
except Exception as e:
    # 如果用户不使用动态 Pillar VFE，可以不安装此库
    pass

from .vfe_template import VFETemplate

class PFNLayerV2(nn.Module):
    """
    点特征网络层（Point Feature Network）：
    负责提取体素/Pillar 内部点的特征，并通过最大池化实现局部全局信息聚合。
    """
    def __init__(self, in_channels, out_channels, use_norm=True, last_layer=False):
        super().__init__()
        self.last_vfe = last_layer  # 是否是最后一层 VFE
        self.use_norm = use_norm
        # 如果不是最后一层，输出通道减半，因为后面会做 cat 拼接（PointNet 风格）
        if not self.last_vfe:
            out_channels = out_channels // 2

        if self.use_norm:
            # 使用 BatchNorm 时通常 bias=False
            self.linear = nn.Linear(in_channels, out_channels, bias=False)
            self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        else:
            self.linear = nn.Linear(in_channels, out_channels, bias=True)

        self.relu = nn.ReLU()

    def forward(self, inputs, unq_inv):
        """
        inputs: 输入的点特征 (N, C)
        unq_inv: 每个点对应的体素索引映射 (N,)
        """
        x = self.linear(inputs)
        x = self.norm(x) if self.use_norm else x
        x = self.relu(x)
        
        # 核心：使用 scatter_max 在每个体素（由 unq_inv 定义）内取最大值，实现局部特征聚合
        x_max = torch_scatter.scatter_max(x, unq_inv, dim=0)[0]

        if self.last_vfe:
            # 最后一层：直接返回聚合后的体素特征
            return x_max
        else:
            # 中间层：将点特征与所属体素的最大特征拼接，让点感知其所在的局部环境
            x_concatenated = torch.cat([x, x_max[unq_inv, :]], dim=1)
            return x_concatenated


class DynamicPillarVFE(VFETemplate):
    """
    2D 动态 Pillar 编码器：
    将原始点云转化为 2D 鸟瞰图下的 Pillar 特征。
    """
    def __init__(self, model_cfg, num_point_features, voxel_size, grid_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        
        # 计算总输入维度：原始特征 + 簇中心偏移(3) + 体素中心偏移(3)
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        # 构建 PFN 层序列
        pfn_layers = []
        for i in range(len(num_filters) - 1):
            pfn_layers.append(
                PFNLayerV2(num_filters[i], num_filters[i + 1], self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        # 预计算体素和偏移参数
        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        # 坐标展平系数
        self.scale_xy = grid_size[0] * grid_size[1]
        self.scale_y = grid_size[1]

        # 移动到 GPU 的超参数
        self.grid_size = torch.tensor(grid_size).cuda()
        self.voxel_size = torch.tensor(voxel_size).cuda()
        self.point_cloud_range = torch.tensor(point_cloud_range).cuda()

    def forward(self, batch_dict, **kwargs):
        points = batch_dict['points']  # 输入点云格式: [batch_idx, x, y, z, i, ...]

        # 1. 计算点所属的 2D 网格坐标
        points_coords = torch.floor((points[:, [1,2]] - self.point_cloud_range[[0,1]]) / self.voxel_size[[0,1]]).int()
        # 2. 边界检查，过滤范围外的点
        mask = ((points_coords >= 0) & (points_coords < self.grid_size[[0,1]])).all(dim=1)
        points, points_coords = points[mask], points_coords[mask]
        points_xyz = points[:, [1, 2, 3]].contiguous()

        # 3. 生成唯一的体素 ID：(batch_idx * scale_xy) + (x * scale_y) + y
        merge_coords = points[:, 0].int() * self.scale_xy + \
                       points_coords[:, 0] * self.scale_y + \
                       points_coords[:, 1]

        # 4. 找到所有唯一的体素，unq_inv 记录了每个点属于哪个唯一体素
        unq_coords, unq_inv, unq_cnt = torch.unique(merge_coords, return_inverse=True, return_counts=True, dim=0)

        # 5. 特征增强 A：计算点相对于体素内点集均值的偏移
        points_mean = torch_scatter.scatter_mean(points_xyz, unq_inv, dim=0)
        f_cluster = points_xyz - points_mean[unq_inv, :]

        # 6. 特征增强 B：计算点相对于体素几何中心的偏移
        f_center = torch.zeros_like(points_xyz)
        f_center[:, 0] = points_xyz[:, 0] - (points_coords[:, 0].to(points_xyz.dtype) * self.voxel_x + self.x_offset)
        f_center[:, 1] = points_xyz[:, 1] - (points_coords[:, 1].to(points_xyz.dtype) * self.voxel_y + self.y_offset)
        f_center[:, 2] = points_xyz[:, 2] - self.z_offset

        # 7. 拼接所有特征 [原始特征, 簇内偏移, 中心偏移, 距离(可选)]
        if self.use_absolute_xyz:
            features = [points[:, 1:], f_cluster, f_center]
        else:
            features = [points[:, 4:], f_cluster, f_center]

        if self.with_distance:
            points_dist = torch.norm(points[:, 1:4], 2, dim=1, keepdim=True)
            features.append(points_dist)
        features = torch.cat(features, dim=-1)

        # 8. 通过 PFN 层提取高维特征
        for pfn in self.pfn_layers:
            features = pfn(features, unq_inv)

        # 9. 还原体素坐标 [batch_idx, 0, y, x] 以适配框架标准
        unq_coords = unq_coords.int()
        voxel_coords = torch.stack((unq_coords // self.scale_xy,
                                    (unq_coords % self.scale_xy) // self.scale_y,
                                    unq_coords % self.scale_y,
                                    torch.zeros(unq_coords.shape[0]).to(unq_coords.device).int()
                                    ), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]]  # 顺序调整

        batch_dict['pillar_features'] = batch_dict['voxel_features'] = features
        batch_dict['voxel_coords'] = voxel_coords
        return batch_dict


class DynamicPillarVFE_3d(VFETemplate):
    """
    3D 动态体素编码器：
    逻辑与 2D 版本一致，但增加了 Z 轴划分，生成 3D 稀疏体素。
    """
    def __init__(self, model_cfg, num_point_features, voxel_size, grid_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)
        # 初始化逻辑与 2D 版本基本一致，仅 scale 计算包含 Z 轴
        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        num_filters = [num_point_features] + list(self.num_filters)
        self.pfn_layers = nn.ModuleList([
            PFNLayerV2(num_filters[i], num_filters[i+1], self.use_norm, last_layer=(i >= len(num_filters)-2))
            for i in range(len(num_filters)-1)
        ])

        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        # 3D 展平系数：包含 XYZ 三个维度
        self.scale_xyz = grid_size[0] * grid_size[1] * grid_size[2]
        self.scale_yz = grid_size[1] * grid_size[2]
        self.scale_z = grid_size[2]

        self.grid_size = torch.tensor(grid_size).cuda()
        self.voxel_size = torch.tensor(voxel_size).cuda()
        self.point_cloud_range = torch.tensor(point_cloud_range).cuda()

    def forward(self, batch_dict, **kwargs):
        points = batch_dict['points']

        # 1. 计算点所属的 3D 体素坐标 (x, y, z)
        points_coords = torch.floor((points[:, [1,2,3]] - self.point_cloud_range[[0,1,2]]) / self.voxel_size[[0,1,2]]).int()
        mask = ((points_coords >= 0) & (points_coords < self.grid_size[[0,1,2]])).all(dim=1)
        points, points_coords = points[mask], points_coords[mask]
        points_xyz = points[:, [1, 2, 3]].contiguous()

        # 2. 生成唯一的 3D 体素 ID
        merge_coords = points[:, 0].int() * self.scale_xyz + \
                       points_coords[:, 0] * self.scale_yz + \
                       points_coords[:, 1] * self.scale_z + \
                       points_coords[:, 2]

        unq_coords, unq_inv, unq_cnt = torch.unique(merge_coords, return_inverse=True, return_counts=True, dim=0)

        # 3. 特征工程 (与 2D 版本逻辑一致)
        points_mean = torch_scatter.scatter_mean(points_xyz, unq_inv, dim=0)
        f_cluster = points_xyz - points_mean[unq_inv, :]
        f_center = torch.zeros_like(points_xyz)
        f_center[:, 0] = points_xyz[:, 0] - (points_coords[:, 0].to(points_xyz.dtype) * self.voxel_x + self.x_offset)
        f_center[:, 1] = points_xyz[:, 1] - (points_coords[:, 1].to(points_xyz.dtype) * self.voxel_y + self.y_offset)
        f_center[:, 2] = points_xyz[:, 2] - (points_coords[:, 2].to(points_xyz.dtype) * self.voxel_z + self.z_offset)

        features = [points[:, 1:], f_cluster, f_center] if self.use_absolute_xyz else [points[:, 4:], f_cluster, f_center]
        if self.with_distance:
            features.append(torch.norm(points[:, 1:4], 2, dim=1, keepdim=True))
        features = torch.cat(features, dim=-1)

        # 4. PFN 特征提取
        for pfn in self.pfn_layers:
            features = pfn(features, unq_inv)

        # 5. 还原 3D 体素坐标 [batch_idx, z, y, x]
        unq_coords = unq_coords.int()
        voxel_coords = torch.stack((unq_coords // self.scale_xyz,
                                    (unq_coords % self.scale_xyz) // self.scale_yz,
                                    (unq_coords % self.scale_yz) // self.scale_z,
                                    unq_coords % self.scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]]

        batch_dict['pillar_features'] = batch_dict['voxel_features'] = features
        batch_dict['voxel_coords'] = voxel_coords
        return batch_dict