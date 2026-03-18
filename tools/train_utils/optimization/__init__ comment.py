from functools import partial

import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_sched

# 导入自定义的包装器和学习率调度器（通常源自 fastai 库）
from .fastai_optim import OptimWrapper
from .learning_schedules_fastai import CosineWarmupLR, OneCycle

def build_optimizer(model, optim_cfg):
    """
    根据配置文件构建优化器
    Args:
        model: 构建好的神经网络对象，用于获取待优化参数
        optim_cfg: 配置文件中的优化参数 (如 LR, WEIGHT_DECAY 等)
    Returns:
        optimizer: 实例化后的优化器对象
    """
    
    # --- 情况 1: 标准 Adam 优化器 ---
    if optim_cfg.OPTIMIZER == 'adam':
        # optim.Adam(参数列表, 学习率, 权重衰减)
        optimizer = optim.Adam(model.parameters(), lr=optim_cfg.LR, weight_decay=optim_cfg.WEIGHT_DECAY)
    
    # --- 情况 2: 标准 SGD 优化器 ---
    elif optim_cfg.OPTIMIZER == 'sgd':
        # optim.SGD(参数列表, 学习率, 权重衰减, 动量)
        optimizer = optim.SGD(
            model.parameters(), lr=optim_cfg.LR, weight_decay=optim_cfg.WEIGHT_DECAY,
            momentum=optim_cfg.MOMENTUM
        )
    
    # --- 情况 3: Adam OneCycle 策略 (Transformer/DSVT 常用) ---
    # 这部分使用了类似 fastai 的结构，将模型拆分为层组（Layer Groups）进行差异化管理
    elif optim_cfg.OPTIMIZER == 'adam_onecycle':
        # 普通的 Adam 将整个模型视为一个整体。而 Adam_OneCycle 结合了：
        # 模型展平 (flatten_model)：这样优化器可以精确地控制到每一个子层，甚至可以给 VFE 设一个学习率，给 DSVT 设另一个。
        # True WD (Decoupled Weight Decay)：传统的 Adam 在处理权重衰减时会受到梯度的干扰，
        # 而 true_wd=True 使其表现更接近 AdamW，这对于 Transformer（如 DSVT）的稳定性至关重要。
        # DSVT 是基于 Transformer 的，这类模型在训练初期如果学习率太大会崩掉（NaN），如果太小又收敛慢。
        # OneCycle 策略提供了一个 “从小到大，再到极小” 的动态过程（Warmup -> Annealing）。
        # 这种策略像是在给模型“热身”，极大地提高了 3D 检测任务的收敛速度和最终精度。

        # 辅助函数：获取当前模块的直接子模块列表
        def children(m: nn.Module):
            return list(m.children())

        # 辅助函数：统计子模块数量
        def num_children(m: nn.Module) -> int:
            return len(children(m))

        # 递归函数：将复杂的嵌套模型“展平”为基础层列表（如 Linear, Conv2d 等）
        flatten_model = lambda m: sum(map(flatten_model, m.children()), []) if num_children(m) else [m]
        
        # 将展平后的所有层重新封装进一个 Sequential，形成一个“层组”
        # 它的作用： 如果你有三个操作：卷积 -> 激活 -> 池化。你可以把它们塞进一个 nn.Sequential 里。
        # 逻辑： 当数据进入这个容器时，它会严格按照你塞进去的顺序，先过 A，再过 B，最后过 C。
        get_layer_groups = lambda m: [nn.Sequential(*flatten_model(m))]

        # 使用 partial 固定 Adam 的超参数 betas，生成一个配置好的构造函数
        optimizer_func = partial(optim.Adam, betas=(0.9, 0.99))
        
        # 创建 OptimWrapper 包装器：
        # 它整合了 Adam 和 OneCycle 学习率策略需要的特性（如真正的权重衰减 True WD）
        optimizer = OptimWrapper.create(
            optimizer_func, 
            3e-3,                      # 初始学习率（通常会被后续的 Scheduler 覆盖）
            get_layer_groups(model),   # 传入层组
            wd=optim_cfg.WEIGHT_DECAY, # 权重衰减系数
            true_wd=True,              # 启用分步权重衰减 (AdamW 的核心特性)
            bn_wd=True                 # 是否对 BatchNorm 层执行权重衰减
        )
        
    else:
        # 如果 YAML 里写的优化器名字不在上述范围内，直接报错
        raise NotImplementedError

    return optimizer

def build_scheduler(optimizer, total_iters_each_epoch, total_epochs, last_epoch, optim_cfg):
    """
    构建学习率调度器
    Args:
        optimizer: 之前构建好的优化器对象
        total_iters_each_epoch: 每一轮 Epoch 包含的 Iteration 数量 (由 len(train_loader) 决定)
        total_epochs: 总训练轮数
        last_epoch: 上一次训练结束的轮数（用于断点续训）
        optim_cfg: 配置文件中的优化参数
    """
    
    # --- 1. 计算阶梯式衰减的步数 ---
    # 将配置文件中按 Epoch 定义的衰减点（如 [15, 30]）转换为按 Iteration 定义的步数
    decay_steps = [x * total_iters_each_epoch for x in optim_cfg.DECAY_STEP_LIST]

    def lr_lbmd(cur_epoch):
        """
        Lambda 函数：定义非 OneCycle 模式下的衰减逻辑
        cur_epoch: 这里实际代表当前的 iteration 步数
        """
        cur_decay = 1
        for decay_step in decay_steps:
            # 如果当前步数超过了设定的衰减点，就乘上衰减系数 (如 0.1)
            if cur_epoch >= decay_step:
                cur_decay = cur_decay * optim_cfg.LR_DECAY
        
        # 返回衰减系数，但确保不低于 LR_CLIP 设定的最小值（防止学习率变得太小没效果）
        return max(cur_decay, optim_cfg.LR_CLIP / optim_cfg.LR)

    lr_warmup_scheduler = None
    # 计算整个训练过程的总步数（总轮数 * 每轮步数）
    total_steps = total_iters_each_epoch * total_epochs
    
    # --- 2. 分情况构建调度器 ---

    # 情况 A: 如果使用的是 Adam_OneCycle (DSVT 等 Transformer 模型的标配)
    if optim_cfg.OPTIMIZER == 'adam_onecycle':
        # OneCycle 是一种先升后降的策略，不需要额外的 Warmup 调度器，因为它自带预热过程
        lr_scheduler = OneCycle(
            optimizer, 
            total_steps,           # 总步数
            optim_cfg.LR,          # 最高学习率 (Peak LR)
            list(optim_cfg.MOMS),  # 动量变化范围 (通常是 [0.95, 0.85])
            optim_cfg.DIV_FACTOR,  # 初始学习率 = 最高学习率 / DIV_FACTOR
            optim_cfg.PCT_START    # 学习率上升部分占总训练时间的比例 (通常 30%-40%)
        )
    
    # 情况 B: 其他模式 (如标准的 SGD 或 Adam)
    else:
        # 使用 LambdaLR 配合上面定义的 lr_lbmd 函数实现阶梯衰减
        lr_scheduler = lr_sched.LambdaLR(optimizer, lr_lbmd, last_epoch=last_epoch)

        # 如果开启了 Warmup (预热) 选项
        if optim_cfg.LR_WARMUP:
            # 构建一个余弦预热调度器，在训练初期（WARMUP_EPOCH 阶段）缓慢提升学习率
            lr_warmup_scheduler = CosineWarmupLR(
                optimizer, 
                T_max=optim_cfg.WARMUP_EPOCH * total_iters_each_epoch, # 预热的总 Iteration 数
                eta_min=optim_cfg.LR / optim_cfg.DIV_FACTOR           # 预热开始时的极低学习率
            )

    return lr_scheduler, lr_warmup_scheduler