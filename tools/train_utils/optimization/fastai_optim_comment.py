# 兼容不同版本的 Python 迭代器导入
try:
    from collections.abc import Iterable
except:
    from collections import Iterable

import torch
from torch import nn
from torch._utils import _unflatten_dense_tensors
from torch.nn.utils import parameters_to_vector

# 定义所有的 BatchNormalization 类型，用于后续特殊处理
bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)

def split_bn_bias(layer_groups):
    "将 layer_groups 中的层拆分为：普通层组 和 BatchNorm/Bias 层组"
    split_groups = []
    for l in layer_groups:
        l1, l2 = [], [] # l1 存非 BN 层，l2 存 BN 层
        for c in l.children():
            if isinstance(c, bn_types):
                l2.append(c)
            else:
                l1.append(c)
        # 将拆分后的两部分分别包装成 nn.Sequential 并存入列表
        split_groups += [nn.Sequential(*l1), nn.Sequential(*l2)]
    return split_groups

def get_master(layer_groups, flat_master: bool = False):
    "生成两份列表：一份是 FP16 的模型参数，一份是 FP32 的主权重（Master Params）"
    split_groups = split_bn_bias(layer_groups)
    # 提取所有需要梯度的参数
    model_params = [[param for param in lg.parameters() if param.requires_grad] for lg in split_groups]
    
    if flat_master:
        # 如果开启 flat_master，将一组参数展平为一个连续的向量，提高存取效率
        master_params = []
        for lg in model_params:
            if len(lg) != 0:
                # 转换数据为 float32 类型的向量
                mp = parameters_to_vector([param.data.float() for param in lg])
                mp = torch.nn.Parameter(mp, requires_grad=True)
                if mp.grad is None: mp.grad = mp.new(*mp.size())
                master_params.append([mp])
            else:
                master_params.append([])
        return model_params, master_params
    else:
        # 标准模式：直接克隆一份 FP32 的权重
        master_params = [[param.clone().float().detach() for param in lg] for lg in model_params]
        for mp in master_params:
            for param in mp: param.requires_grad = True
        return model_params, master_params

def model_g2master_g(model_params, master_params, flat_master: bool = False) -> None:
    "将 FP16 模型计算出的梯度 (model_params.grad) 拷贝给 FP32 的主权重梯度"
    if flat_master:
        for model_group, master_group in zip(model_params, master_params):
            if len(master_group) != 0:
                # 将分散的梯度展平后拷贝给 master
                master_group[0].grad.data.copy_(parameters_to_vector([p.grad.data.float() for p in model_group]))
    else:
        for model_group, master_group in zip(model_params, master_params):
            for model, master in zip(model_group, master_group):
                if model.grad is not None:
                    if master.grad is None: master.grad = master.data.new(*master.data.size())
                    master.grad.data.copy_(model.grad.data)
                else:
                    master.grad = None

def master2model(model_params, master_params, flat_master: bool = False) -> None:
    "优化器更新完 FP32 的主权重后，将其拷贝回 FP16 的模型权重"
    if flat_master:
        for model_group, master_group in zip(model_params, master_params):
            if len(model_group) != 0:
                # 将展平的向量恢复成原来的各层形状并拷贝
                for model, master in zip(model_group, _unflatten_dense_tensors(master_group[0].data, model_group)):
                    model.data.copy_(master)
    else:
        for model_group, master_group in zip(model_params, master_params):
            for model, master in zip(model_group, master_group): model.data.copy_(master.data)

class OptimWrapper():
    "优化器包装类，简化超参数（如 LR, WD）的动态修改"
    def __init__(self, opt, wd, true_wd: bool = False, bn_wd: bool = True):
        self.opt, self.true_wd, self.bn_wd = opt, true_wd, bn_wd
        # 读取原生优化器支持的参数（如 momentum, betas 等）
        self.opt_keys = list(self.opt.param_groups[0].keys())
        self.opt_keys.remove('params')
        self.read_defaults() # 初始化内部超参数记录
        self.wd = wd

    @classmethod
    def create(cls, opt_func, lr, layer_groups, **kwargs):
        "静态方法：从基础优化器函数和层组创建包装器"
        split_groups = split_bn_bias(layer_groups) # 拆分 BN 层
        # 初始化时将每组参数的学习率设为 0，后续由调度器统一分配
        opt = opt_func([{'params': trainable_params(l), 'lr': 0} for l in split_groups])
        opt = cls(opt, **kwargs)
        # 将传入的学习率分配到各层组
        opt.lr, opt.opt_func = listify(lr, layer_groups), opt_func
        return opt

    def step(self) -> None:
        "执行优化步骤：包含 True Weight Decay 处理"
        if self.true_wd:
            # 核心实现：在执行梯度更新前，直接在原始权重上按比例扣除 WD
            # 公式: w = w * (1 - wd * lr)
            for lr, wd, pg1, pg2 in zip(self._lr, self._wd, self.opt.param_groups[::2], self.opt.param_groups[1::2]):
                for p in pg1['params']: # 普通层
                    if p.requires_grad is False: continue
                    p.data.mul_(1 - wd * lr)
                if self.bn_wd: # 如果设置了 BN 层也需要衰减
                    for p in pg2['params']:
                        if p.requires_grad is False: continue
                        p.data.mul_(1 - wd * lr)
            # 既然手动处理了 WD，就将原生优化器的 weight_decay 设为 0，防止重复计算
            self.set_val('weight_decay', listify(0, self._wd))
        
        self.opt.step() # 调用底层原生优化器的更新逻辑

    # 使用 @property 将复杂的字典访问简化为属性访问 (如 opt.lr = 0.01)
    @property
    def lr(self) -> float: return self._lr[-1]
    
    @lr.setter
    def lr(self, val: float) -> None:
        self._lr = self.set_val('lr', listify(val, self._lr))

    # 同理设置 Momentum, Beta (Adam 的衰减系数) 和 Weight Decay
    @property
    def wd(self) -> float: return self._wd[-1]
    
    @wd.setter
    def wd(self, val: float) -> None:
        if not self.true_wd: 
            # 如果不是 True WD，则将 WD 传给底层的原生优化器逻辑
            self.set_val('weight_decay', listify(val, self._wd), bn_groups=self.bn_wd)
        self._wd = listify(val, self._wd)

class FastAIMixedOptim(OptimWrapper):
    "专为 FP16 训练设计的混合精度优化器包装器"
    @classmethod
    def create(cls, opt_func, lr, layer_groups, model, flat_master=False, loss_scale=512.0, **kwargs):
        # 1. 创建基础包装器
        opt = OptimWrapper.create(opt_func, lr, layer_groups, **kwargs)
        # 2. 初始化 Master Params (FP32)
        opt.model_params, opt.master_params = get_master(layer_groups, flat_master)
        opt.flat_master = flat_master
        opt.loss_scale = loss_scale
        opt.model = model
        
        # 3. 将底层优化器管理的参数替换为 FP32 的 Master Params
        # 这样优化器的所有状态（如 Adam 的动量 m, v）都以高精度存储
        lrs = [lr for lr in opt._lr for _ in range(2)]
        opt_params = [{'params': mp, 'lr': lr} for mp, lr in zip(opt.master_params, lrs)]
        opt.opt = opt_func(opt_params)
        return opt

    def step(self):
        # 1. 梯度拷贝：FP16 模型梯度 -> FP32 Master 梯度
        model_g2master_g(self.model_params, self.master_params, self.flat_master)
        # 2. 梯度缩放：取消为了防止溢出而进行的 loss_scale 缩放
        for group in self.master_params:
            for param in group: param.grad.div_(self.loss_scale)
        # 3. 调用父类方法进行权重更新
        super(FastAIMixedOptim, self).step()
        # 4. 清理模型梯度
        self.model.zero_grad()
        # 5. 权重拷贝：FP32 Master 权重 -> FP16 模型权重，供下一轮 Forward 使用
        master2model(self.model_params, self.master_params, self.flat_master)