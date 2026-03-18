import _init_path            # 初始化路径，将当前项目根目录添加到 sys.path，确保能正确导入 pcdet 模块
import argparse              # 命令行参数解析库
import datetime              # 时间处理库，用于生成带时间戳的日志文件名
import glob                  # 文件模式匹配，用于在文件夹中查找 .pth 权重文件
import os                    # 操作系统接口，用于路径处理和环境变量设置
import re                    # 正则表达式，用于从文件名中提取 epoch 数字
import time                  # 时间库，用于评估过程中的休眠等待
from pathlib import Path     # 面向对象的路径处理库

import numpy as np           # 数值计算库
import torch                 # PyTorch 深度学习框架
from tensorboardX import SummaryWriter  # TensorBoard 可视化工具

from eval_utils import eval_utils  # 导入评估工具函数，包含推理和计算指标的逻辑
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file # 配置管理工具
from pcdet.datasets import build_dataloader  # 构建数据集加载器
from pcdet.models import build_network        # 根据配置构建神经网络模型
from pcdet.utils import common_utils         # 通用工具函数（如初始化分布式、创建日志等）


def parse_config():
    """解析命令行参数并合并到全局配置 cfg 中"""
    parser = argparse.ArgumentParser(description='参数解析器')
    # 基础配置参数
    parser.add_argument('--cfg_file', type=str, default=None, help='指定训练/评估的配置文件 (.yaml)')
    parser.add_argument('--batch_size', type=int, default=None, required=False, help='评估时的 batch size')
    parser.add_argument('--workers', type=int, default=4, help='dataloader 的线程数')
    parser.add_argument('--extra_tag', type=str, default='default', help='实验的额外标签，用于区分输出目录')
    parser.add_argument('--ckpt', type=str, default=None, help='指定要评估的权重文件路径')
    parser.add_argument('--pretrained_model', type=str, default=None, help='预训练模型路径')
    
    # 分布式相关参数
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none', help='分布式启动方式')
    parser.add_argument('--tcp_port', type=int, default=18888, help='分布式训练的 TCP 端口')
    parser.add_argument('--local_rank', type=int, default=0, help='分布式训练的本地排名')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='通过命令行直接修改 yaml 中的配置项')

    # 循环评估相关参数（用于训练过程中实时评估）
    parser.add_argument('--max_waiting_mins', type=int, default=30, help='找不到新权重时的最大等待时间（分钟）')
    parser.add_argument('--start_epoch', type=int, default=0, help='从哪个 epoch 开始评估')
    parser.add_argument('--eval_tag', type=str, default='default', help='当前评估任务的标签')
    parser.add_argument('--eval_all', action='store_true', default=False, help='是否评估文件夹下所有的权重文件')
    parser.add_argument('--ckpt_dir', type=str, default=None, help='指定要批量评估的权重文件夹路径')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='是否将评估结果保存到文件')
    parser.add_argument('--infer_time', action='store_true', default=False, help='是否计算推理延迟/耗时')

    args = parser.parse_args()

    # 加载 YAML 配置文件并解析
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem  # 提取配置文件名作为 TAG
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # 提取实验组路径

    np.random.seed(1024) # 设置随机种子以保证结果可复现

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg) # 将命令行传入的额外配置合并到 cfg 中

    return args, cfg


def eval_single_ckpt(model, test_loader, args, eval_output_dir, logger, epoch_id, dist_test=False):
    """评估单个权重文件"""
    # 加载权重参数到模型中
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=dist_test, 
                                pre_trained_path=args.pretrained_model)
    model.cuda() # 模型送入 GPU
    
    # 执行单轮评估逻辑
    eval_utils.eval_one_epoch(
        cfg, args, model, test_loader, epoch_id, logger, dist_test=dist_test,
        result_dir=eval_output_dir
    )


def get_no_evaluated_ckpt(ckpt_dir, ckpt_record_file, args):
    """在指定目录下查找尚未进行过评估的权重文件"""
    ckpt_list = glob.glob(os.path.join(ckpt_dir, '*checkpoint_epoch_*.pth'))
    ckpt_list.sort(key=os.path.getmtime) # 按照文件修改时间排序，确保按训练顺序评估
    
    # 读取已经评估过的 checkpoint 记录文件
    evaluated_ckpt_list = [float(x.strip()) for x in open(ckpt_record_file, 'r').readlines()]

    for cur_ckpt in ckpt_list:
        # 使用正则提取文件名中的 epoch 数字
        num_list = re.findall('checkpoint_epoch_(.*).pth', cur_ckpt)
        if num_list.__len__() == 0:
            continue

        epoch_id = num_list[-1]
        if 'optim' in epoch_id: # 忽略优化器状态文件
            continue
        # 如果该 epoch 不在已评估列表中，且大于等于设定的起始 epoch，则返回该文件
        if float(epoch_id) not in evaluated_ckpt_list and int(float(epoch_id)) >= args.start_epoch:
            return epoch_id, cur_ckpt
    return -1, None


def repeat_eval_ckpt(model, test_loader, args, eval_output_dir, logger, ckpt_dir, dist_test=False):
    """循环监听并评估目录中新产生的权重（用于训练同步评估）"""
    # 定义已评估列表的保存路径
    ckpt_record_file = eval_output_dir / ('eval_list_%s.txt' % cfg.DATA_CONFIG.DATA_SPLIT['test'])
    with open(ckpt_record_file, 'a'): # 如果文件不存在则创建
        pass

    # 初始化 TensorBoard 日志
    if cfg.LOCAL_RANK == 0:
        tb_log = SummaryWriter(log_dir=str(eval_output_dir / ('tensorboard_%s' % cfg.DATA_CONFIG.DATA_SPLIT['test'])))
    
    total_time = 0      # 累计等待时间
    first_eval = True   # 标记是否是第一次评估

    while True:
        # 获取一个尚未评估的权重
        cur_epoch_id, cur_ckpt = get_no_evaluated_ckpt(ckpt_dir, ckpt_record_file, args)
        
        # 如果没找到新权重
        if cur_epoch_id == -1 or int(float(cur_epoch_id)) < args.start_epoch:
            wait_second = 30
            if cfg.LOCAL_RANK == 0:
                print('等待 %s 秒以进行下一次检查 (进度: %.1f / %d 分钟): %s \r'
                      % (wait_second, total_time * 1.0 / 60, args.max_waiting_mins, ckpt_dir), end='', flush=True)
            time.sleep(wait_second)
            total_time += 30
            # 如果超过最大等待时间且不是第一次评估，则认为训练已结束，退出循环
            if total_time > args.max_waiting_mins * 60 and (first_eval is False):
                break
            continue

        total_time = 0      # 找到新权重后，重置等待时间
        first_eval = False

        # 加载权重并评估
        model.load_params_from_file(filename=cur_ckpt, logger=logger, to_cpu=dist_test)
        model.cuda()

        # 设置当前 epoch 的结果输出目录
        cur_result_dir = eval_output_dir / ('epoch_%s' % cur_epoch_id) / cfg.DATA_CONFIG.DATA_SPLIT['test']
        
        # 执行评估并获取返回的 TensorBoard 字典（包含 mAP 等指标）
        tb_dict = eval_utils.eval_one_epoch(
            cfg, args, model, test_loader, cur_epoch_id, logger, dist_test=dist_test,
            result_dir=cur_result_dir
        )

        # 在主进程中将指标写入 TensorBoard
        if cfg.LOCAL_RANK == 0:
            for key, val in tb_dict.items():
                tb_log.add_scalar(key, val, cur_epoch_id)

        # 在记录文件中登记该 epoch 已完成评估
        with open(ckpt_record_file, 'a') as f:
            print('%s' % cur_epoch_id, file=f)
        logger.info('Epoch %s 评估完成' % cur_epoch_id)


def main():
    # 1. 解析配置
    args, cfg = parse_config()

    # 如果需要测量推理耗时，设置 CUDA 为阻塞模式以获得准确时间
    if args.infer_time:
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    # 2. 初始化分布式测试环境
    if args.launcher == 'none':
        dist_test = False
        total_gpus = 1
    else:
        # 根据启动器初始化分布式，获取总 GPU 数和本地 Rank
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_test = True

    # 3. 计算单卡 Batch Size
    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, '总 Batch size 必须能被 GPU 数量整除'
        args.batch_size = args.batch_size // total_gpus

    # 4. 创建输出和日志目录
    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_output_dir = output_dir / 'eval'

    # 确定评估结果的存放路径
    if not args.eval_all:
        # 如果是单权重评估，从文件名中找 epoch 数字
        num_list = re.findall(r'\d+', args.ckpt) if args.ckpt is not None else []
        epoch_id = num_list[-1] if num_list.__len__() > 0 else 'no_number'
        eval_output_dir = eval_output_dir / ('epoch_%s' % epoch_id) / cfg.DATA_CONFIG.DATA_SPLIT['test']
    else:
        # 如果是批量评估，放在 eval_all 目录下
        eval_output_dir = eval_output_dir / 'eval_all_default'

    if args.eval_tag is not None:
        eval_output_dir = eval_output_dir / args.eval_tag

    eval_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建日志文件
    log_file = eval_output_dir / ('log_eval_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # 5. 记录环境信息和配置信息到日志
    logger.info('********************** 开始日志记录 **********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_test:
        logger.info('总 batch_size: %d' % (total_gpus * args.batch_size))
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)

    # 权重搜索目录
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else output_dir / 'ckpt'

    # 6. 构建数据加载器 (DataLoader)
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_test, workers=args.workers, logger=logger, training=False
    )

    # 7. 构建模型
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    
    # 8. 开始评估逻辑（关闭梯度计算）
    with torch.no_grad():
        if args.eval_all:
            # 批量或循环评估模式
            repeat_eval_ckpt(model, test_loader, args, eval_output_dir, logger, ckpt_dir, dist_test=dist_test)
        else:
            # 单一权重评估模式
            eval_single_ckpt(model, test_loader, args, eval_output_dir, logger, epoch_id, dist_test=dist_test)


if __name__ == '__main__':
    main()