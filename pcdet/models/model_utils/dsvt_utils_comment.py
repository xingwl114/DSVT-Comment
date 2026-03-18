import torch
import torch.nn as nn
import numpy as np
# 从 pcdet 底层算子库中导入自定义的 CUDA 算子：用于计算组内索引
from pcdet.ops.ingroup_inds.ingroup_inds_op import ingroup_inds

# 给 CUDA 算子起个别名，方便后续调用
get_inner_win_inds_cuda = ingroup_inds

class PositionEmbeddingLearned(nn.Module):
    """
    绝对位置编码，通过神经网络学习得到。
    """
    def __init__(self, input_channel, num_pos_feats):
        super().__init__()
        # 这是一个小型的 MLP 结构
        self.position_embedding_head = nn.Sequential(
            nn.Linear(input_channel, num_pos_feats), # 输入 xyz (3维) -> 映射到中间维度
            nn.BatchNorm1d(num_pos_feats),           # 归一化，稳定训练
            nn.ReLU(inplace=True),
            nn.Linear(num_pos_feats, num_pos_feats)) # 最终输出位置特征

    def forward(self, xyz):
        # 输入 xyz 坐标，输出对应的特征向量
        position_embedding = self.position_embedding_head(xyz)
        return position_embedding

@torch.no_grad()
def get_window_coors(coors, sparse_shape, window_shape, do_shift, shift_list=None, return_win_coors=False):
    """
    计算体素所属的窗口索引及其在窗口内的相对坐标。
    """
    # 1. 自动适配 2D (Pillar) 或 3D 窗口形状
    if len(window_shape) == 2:
        win_shape_x, win_shape_y = window_shape
        win_shape_z = sparse_shape[-1]
    else:
        win_shape_x, win_shape_y, win_shape_z = window_shape

    sparse_shape_x, sparse_shape_y, sparse_shape_z = sparse_shape
    assert sparse_shape_z < sparse_shape_x, '检查维度顺序是否正确'

    # 2. 计算整个场景在三个维度上分别有多少个窗口
    # +1 是为了给 Shift (移位) 操作留出余量，防止边界溢出
    max_num_win_x = int(np.ceil((sparse_shape_x / win_shape_x)) + 1)
    max_num_win_y = int(np.ceil((sparse_shape_y / win_shape_y)) + 1)
    max_num_win_z = int(np.ceil((sparse_shape_z / win_shape_z))) # z轴通常不加
    max_num_win_per_sample = max_num_win_x * max_num_win_y * max_num_win_z

    # 3. 处理移位逻辑 (Shifted Window Mechanism)
    # 如果开启 do_shift，窗口会滑动半个窗口大小，从而打破原有的边界，让相邻窗口能交换信息
    if do_shift:
        if shift_list is not None:
            shift_x, shift_y, shift_z = shift_list[0], shift_list[1], shift_list[2]
        else:
            shift_x, shift_y, shift_z = win_shape_x // 2, win_shape_y // 2, win_shape_z // 2
    else:
        shift_x, shift_y, shift_z = (0, 0, 0) # 如果不 shift，偏移量为0
    
    # 兼容性处理：如果 Z 轴只有一层，不进行偏移
    if sparse_shape_z == win_shape_z:
        shift_z = 0

    # 4. 计算加上偏移后的新坐标 (coors 每一行通常是 [batch, z, y, x])
    shifted_coors_x = coors[:, 3] + shift_x
    shifted_coors_y = coors[:, 2] + shift_y
    shifted_coors_z = coors[:, 1] + shift_z

    # 5. 计算体素落在了哪个窗口的编号 (win_coors)
    win_coors_x = shifted_coors_x // win_shape_x
    win_coors_y = shifted_coors_y // win_shape_y
    win_coors_z = shifted_coors_z // win_shape_z

    # 6. 生成全局唯一的窗口 ID (batch_win_inds)
    # 利用类似“进位制”的方法将 (batch, wx, wy, wz) 压缩成一个大整数
    batch_win_inds = coors[:, 0] * max_num_win_per_sample + \
                        win_coors_x * max_num_win_y * max_num_win_z + \
                        win_coors_y * max_num_win_z + \
                        win_coors_z

    # 7. 计算体素在窗口内部的相对坐标 (0 到 win_shape 之间)
    coors_in_win_x = shifted_coors_x % win_shape_x
    coors_in_win_y = shifted_coors_y % win_shape_y
    coors_in_win_z = shifted_coors_z % win_shape_z
    coors_in_win = torch.stack([coors_in_win_z, coors_in_win_y, coors_in_win_x], dim=-1)

    if return_win_coors:
        batch_win_coords = torch.stack([win_coors_z, win_coors_y, win_coors_x], dim=-1)
        return batch_win_inds, coors_in_win, batch_win_coords
    
    return batch_win_inds, coors_in_win

def get_continous_inds(setnum_per_win):
    """
    给定每个 Window 包含的 Set 数量，生成全局 Set 索引。
    示例输入: setnum_per_win = [1, 2, 1, 3] (表示第0个窗有1个Set，第1个窗有2个...)
    """
    set_num = setnum_per_win.sum().item() # 总共有 7 个 Set
    # 计算累加位置: [1, 3, 4] (这些是每个窗口结束/新窗口开始的边界)
    setnum_per_win_cumsum = torch.cumsum(setnum_per_win, dim=0)[:-1]
    
    # 1. 构造 set_win_inds: 每个 Set 属于哪个窗口的索引
    # 初始全0: [0,0,0,0,0,0,0]
    set_win_inds = torch.full((set_num,), 0, device=setnum_per_win.device)
    # 在边界处标1: [0, 1, 0, 1, 1, 0, 0]
    set_win_inds[setnum_per_win_cumsum] = 1 
    # 累加后变回窗口号: [0, 1, 1, 2, 3, 3, 3] (对应原输入 [1, 2, 1, 3])
    set_win_inds = torch.cumsum(set_win_inds, dim=0) 
    
    # 2. 构造 set_inds_in_win: 每个 Set 在其窗口内部的编号 (0, 1, 2...)
    # 这里的逻辑通过位移和差分巧妙避免了写循环(for loop)，是纯张量运算
    roll_set_win_inds_left = torch.roll(set_win_inds, -1)  # 向左循环滚动一位
    diff = set_win_inds - roll_set_win_inds_left 
    end_pos_mask = diff != 0 # 标记每个窗口最后一个 Set 的位置
    
    template = torch.ones_like(set_win_inds)
    # 在窗口结束位置填入补偿值，使得累加后归零
    template[end_pos_mask] = (setnum_per_win - 1) * -1 
    set_inds_in_win = torch.cumsum(template, dim=0) 
    set_inds_in_win[end_pos_mask] = setnum_per_win # 修正边界值
    set_inds_in_win = set_inds_in_win - 1 # 变成 0-based 索引
    
    # 最终输出: 
    # set_win_inds = [0, 1, 1, 2, 3, 3, 3]
    # set_inds_in_win = [0, 0, 1, 0, 0, 1, 2]
    return set_win_inds, set_inds_in_win