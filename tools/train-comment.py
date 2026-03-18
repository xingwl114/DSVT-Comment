import _init_path            # 初始化路径，将项目根目录添加到 sys.path，确保能正确导入 pcdet 模块
import argparse              # 命令行参数解析库
import datetime              # 时间处理库，用于生成带时间戳的日志文件名
import glob                  # 文件模式匹配，用于在文件夹中查找 .pth 权重文件
import os                    # 操作系统接口，用于路径处理和环境变量设置
from pathlib import Path     # 面向对象的路径处理库
from test import repeat_eval_ckpt # 从同级目录的 test.py 导入循环评估函数

import torch                 # PyTorch 深度学习框架
import torch.nn as nn        # 神经网络模块
from tensorboardX import SummaryWriter # TensorBoard 可视化工具，用于记录训练 Loss 和指标

# 导入 OpenPCDet 内部定义的工具模块
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file # 配置管理
from pcdet.datasets import build_dataloader  # 构建数据集加载器
from pcdet.models import build_network, model_fn_decorator # 构建网络及前向传播装饰器
from pcdet.utils import common_utils         # 通用工具函数（如初始化分布式、随机种子等）
from train_utils.optimization import build_optimizer, build_scheduler # 优化器与学习率调度器
from train_utils.train_utils import train_model # 核心训练循环逻辑


def parse_config():
    """解析命令行参数并合并到全局配置 cfg 中"""
    parser = argparse.ArgumentParser(description='OpenPCDet 训练参数解析器')
    # 基础配置
    parser.add_argument('--cfg_file', type=str, default=None, help='指定训练的配置文件 (.yaml)')
    parser.add_argument('--batch_size', type=int, default=None, required=False, help='每个 GPU 的 batch size')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='训练的总轮数 (Epochs)')
    parser.add_argument('--workers', type=int, default=4, help='数据加载的线程数')
    parser.add_argument('--extra_tag', type=str, default='default', help='实验额外标签，用于区分不同的输出目录')
    parser.add_argument('--ckpt', type=str, default=None, help='指定从哪个权重文件继续训练 (断点续训)')
    parser.add_argument('--pretrained_model', type=str, default=None, help='预训练模型路径 (仅加载权重，不恢复进度)')
    
    # 分布式训练相关
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none', help='分布式启动方式')
    parser.add_argument('--tcp_port', type=int, default=18888, help='分布式训练的 TCP 端口')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='是否使用同步 Batch Normalization (多卡必备)')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='是否固定随机种子以保证结果可复现')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='保存权重的间隔 (Epoch)')
    parser.add_argument('--local_rank', type=int, default=0, help='分布式训练的本地排名')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='最多保留最近多少个权重文件')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='是否将所有 Iter 合并为一个 Epoch')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER, help='通过命令行修改 yaml 中的配置项')

    # 训练后自动评估参数
    parser.add_argument('--max_waiting_mins', type=int, default=0, help='等待权重产生的最大时间 (分钟)')
    parser.add_argument('--start_epoch', type=int, default=0, help='开始评估的 Epoch')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='训练结束后需要评估的最后几个 Epoch 数量')
    
    # 日志与性能监控
    parser.add_argument('--save_to_file', action='store_true', default=False, help='是否将结果保存到文件')
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False, help='是否使用 tqdm 进度条记录日志')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='每隔多少次 Iter 打印一次日志')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='按时间间隔保存权重的秒数')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='关闭 GPU 状态统计显示')
    parser.add_argument('--fp16', action='store_true', default=False, help='开启混合精度训练 (加速且省显存)')

    args = parser.parse_args()

    # 加载 YAML 配置文件并解析
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    # 1. 初始化配置与分布式环境
    args, cfg = parse_config()
    if args.launcher == 'none':
        # dist_train 是 Distributed Training（分布式训练） 的缩写。
        # 它在代码里扮演着一个**“总开关”**的角色，决定了你的模型是“单兵作战”还是“联军协作”
        dist_train = False
        total_gpus = 1
    else:
        # 初始化分布式环境 (NCCL 后端)
        # total_gpus: 整个集群（可能包含多台机器）中总共参与训练的 GPU 数量（即 world_size）。
        # cfg.LOCAL_RANK: 将当前进程的本地编号保存到全局配置对象 cfg 中，方便后续代码判断“我是在哪张卡上运行”。
        # 环境变量设置	设置 MASTER_ADDR 和 MASTER_PORT，让所有 GPU 节点能互相找到。
        # 建立连接	所有的 GPU 进程会通过网络“握手”，确认彼此的状态。
        # 确定身份	每个进程明确自己在全局中的位置（Rank）和本地的位置（Local Rank）。
        # 同步状态	确保所有进程在开始正式训练前都处于同一时间线，防止有的卡跑得快，有的还没启动。
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    # 2. 设置 Batch Size
    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, '总 Batch size 必须能被 GPU 数量整除'
        args.batch_size = args.batch_size // total_gpus

    # 确定总 Epoch 数
    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    # 固定随机种子 (可选)
    # 结果的可复现性：你需要保证别人跑你的代码也能得到一模一样的结果。
    # 便于调试（Debugging）： 固定种子可以让你重新运行代码，并精确地在同一个地方重现这个错误，从而分析原因
    # 公平对比（Fair Comparison）： 当你修改了 DSVT 的一个参数，你希望精度的提升是真的来自于架构修改，而不是因为这次“运气好”抽到了更好的初始权重。
    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    # 3. 创建输出和权重保存目录
    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 创建日志文件
    log_file = output_dir / ('log_train_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # 记录环境信息
    logger.info('********************** 开始记录日志 **********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('总 batch_size: %d' % (total_gpus * args.batch_size))
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    
    # 在主卡备份配置文件
    # 1. 建立结果与配置的“强绑定”
    # 2. 避免“配置漂移” (Config Drift)
    # 3. 避免文件系统冲突
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    # 初始化 TensorBoard 日志
    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    # 4. 构建数据加载器 (Training DataLoader)
    # 如果把模型训练比作厨师炒菜，train_set 就是原材料仓库，train_sampler 是领料单，而 train_loader 就是把洗好切好的菜按份装盘的传菜员
    # train_set (Dataset 对象)：
    # 职责：知道去哪里读点云文件（.bin 或 .npy）。
    # 操作：负责加载单帧点云、过滤超出范围的点、进行数据增强（随机翻转、旋转）以及将点分配到体素中
    # train_sampler (Sampler 对象)：
    # 职责：决定读取数据的顺序。
    # 分布式逻辑：在多卡训练时，它确保每张显卡分到的数据是不重复的，就像把一叠牌均匀发给不同的玩家。
    # train_loader (DataLoader 对象)：
    # 职责：负责并行打包。
    # 操作：它启动多个线程（由 workers 参数指定），同时让 train_set 读取多帧数据，然后通过 collate_batch 函数将它们打包成我们熟悉的 batch_dict
    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )

    # 5. 构建模型与优化器
    # build_network 的执行过程是一个自顶向下的搜索：
    # 根据 MODEL.NAME 找到并创建 Detector（检测器）。
    # Detector 内部根据 VFE.NAME 找到并创建 VFE。
    # Detector 内部根据 BACKBONE_3D.NAME 找到并创建 DSVT
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    if args.sync_bn:
        # 多卡同步 BatchNorm 提高训练稳定性
        # BatchNorm 的任务是：在神经网络的每一层输出后、激活函数之前，强行将数据拉回到一个“标准分布”中。
        # SyncBatchNorm 的魔力：它会跨越所有显卡进行通信，计算出全量数据的真实均值和方差。
        # 虽然这会增加一点点通信开销，但对于 3D 目标检测这类显存占用大、单卡 Batch 极小的任务来说，这是保证模型收敛的救命良药。
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # 将模型的所有参数（Weights）和缓冲区（Buffers）从系统内存（RAM）转移到显卡的显存（VRAM）中
    model.cuda()
    # 创建一个优化器（Optimizer），并将模型中所有需要学习的参数（如权重和偏置）交给它管理。
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # 6. 加载权重 (预训练或恢复训练)
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        # 仅加载权重参数
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        # 加载权重并恢复优化器和训练进度 (Iter/Epoch)
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        # 自动搜索最新的权重文件以进行续训
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    # model.train() 的作用就是告诉模型：“现在是训练时间，请开启所有为训练设计的特殊功能。”**
    # 训练模式 (.train())：BN 层会计算当前 Batch 数据的均值和方差，并利用这些数据来更新它内部记录的“全局均值”和“全局方差”。
    # 训练模式 (.train())：按照设定的概率（如 0.5）随机把一部分神经元的输出变为 0。这是为了防止过拟合，强迫模型不产生依赖。
    model.train()
    if dist_train:
        # 将你的模型包装成一个分布式并行对象，使其能够同时在多张显存中运行，并保持权重的同步。
        # 模型分身：它在每一张 GPU 上都完整地克隆一份你的模型。
        # 数据分发：每一轮训练，不同的 GPU 拿到不同的数据（Batch）。
        # 并行计算：所有 GPU 同时开始跑前向（Forward）和反向（Backward）传播。
        # 梯度聚合 (All-Reduce)：这是最关键的一步。在更新权重前，DDP 会强制所有 GPU 坐下来“开会”，
        # 把各自算出来的梯度加起来求平均，然后再发回给每一张卡。
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
    
    logger.info(model)
    num_total_params = sum([x.numel() for x in model.parameters()])
    logger.info(f'总参数量: {num_total_params}')
    
    # 7. 构建学习率调度器 (Scheduler)
    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # 8. 开始正式训练循环
    logger.info('********************** 开始训练 %s/%s(%s) **********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    train_model(
        model,
        optimizer,
        train_loader,
        model_func=model_fn_decorator(), # 模型前向传播包装器
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch, 
        logger=logger, 
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record, 
        show_gpu_stat=not args.wo_gpu_stat,
        fp16=args.fp16,
        cfg=cfg
    )

    # 清理共享内存 (如果有使用)
    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()

    logger.info('********************** 训练结束 %s/%s(%s) **********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # 9. 训练后的自动评估阶段 (可选)
    logger.info('********************** 开始自动评估 %s/%s(%s) **********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False
    )
    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 仅评估最后指定的几个 Epoch
    args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)

    # 调用 test 脚本中的重复评估逻辑
    repeat_eval_ckpt(
        model.module if dist_train else model,
        test_loader, args, eval_output_dir, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('********************** 评估结束 %s/%s(%s) **********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()