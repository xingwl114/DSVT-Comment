import glob
import os
import torch
import tqdm
import time
import contextlib
from torch.nn.utils import clip_grad_norm_
from pcdet.utils import common_utils, commu_utils

# 尝试导入自动混合精度训练 (AMP) 模块
try:
    import torch.cuda.amp
except:
    # 确保 PyTorch 版本足够新以支持混合精度训练
    pass

def train_one_epoch(model, optimizer, train_loader, model_func, lr_scheduler, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False,
                    use_logger_to_record=False, logger=None, logger_iter_interval=50, cur_epoch=None,
                    total_epochs=None, ckpt_save_dir=None, ckpt_save_time_interval=300, show_gpu_stat=False, fp16=False):
    """
    训练单个 Epoch 的核心函数
    """
    # 如果总迭代次数刚好等于训练加载器长度，则重新初始化迭代器
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    ckpt_save_cnt = 1
    # 计算当前 Epoch 的起始迭代步数（用于断点续训）
    start_it = accumulated_iter % total_it_each_epoch

    # 只在主进程 (rank 0) 初始化进度条和各项统计器
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)
        data_time = common_utils.AverageMeter()     # 数据读取时间统计
        batch_time = common_utils.AverageMeter()    # 整个 Batch 耗时统计
        forward_time = common_utils.AverageMeter()  # 前向传播耗时统计
        loss_disp = common_utils.AverageMeter()     # 总体 Loss 显示统计
        
        # 专门针对特定检测头（如 CenterHead/RCNN）的细分 Loss 统计
        hm_loss_disp = common_utils.AverageMeter()
        loc_loss_disp = common_utils.AverageMeter()
        rcnn_cls_loss_disp = common_utils.AverageMeter()
        rcnn_reg_loss_disp = common_utils.AverageMeter()

    # 初始化混合精度上下文：如果不开启 fp16 则使用空上下文
    amp_ctx = contextlib.nullcontext()
    if fp16:
        # 初始化梯度缩放器，防止 FP16 训练时出现梯度下溢
        scaler = torch.cuda.amp.grad_scaler.GradScaler(init_scale=optim_cfg.get('LOSS_SCALE_FP16', 2.0**16))
        amp_ctx = torch.cuda.amp.autocast()

    end = time.time()
    # 开始迭代当前 Epoch 的每一个 Batch
    for cur_it in range(start_it, total_it_each_epoch):
        try:
            # 1. 数据源头：从 DataLoader 到迭代器
            # 数据内容：这里的 batch 就是我们之前提到的 batch_dict，里面装满了体素特征、4D 坐标（[B, Z, Y, X]）和真值框。
            batch = next(dataloader_iter)
        except StopIteration:
            # 迭代器耗尽则重置
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
            print('new iters')

        data_timer = time.time()
        cur_data_time = data_timer - end # 数据准备时间

        # 更新学习率（每个 Iteration 更新一次）
        lr_scheduler.step(accumulated_iter)

        # 获取当前学习率
        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        # 记录学习率到 TensorBoard
        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train() # 设置为训练模式
        optimizer.zero_grad() # 清空梯度

        # --- 核心训练步 (前向 + 反向) ---
        with amp_ctx:
            # 2. 前向传播：进入模型内部 (DSVT)
            # model_func 内部会调用 model(batch) 并计算 loss
            # 重点：这就是数据进入 DSVT 的时刻。DSVT 提取特征后，信息继续流向检测头计算损失。
            # loss: 一个标量张量，代表预测与真实的差距。
            # tb_dict: 包含细分损失（如 hm_loss heatmap 损失）的字典，用于后续绘图。
            # disp_dict: 简化的字典，用于进度条实时显示。
            loss, tb_dict, disp_dict = model_func(model, batch)
            
            if fp16:
                # AMP 模式下的反向传播
                assert loss.dtype is torch.float32
                scaler.scale(loss).backward() # 缩放 Loss 并反向
                scaler.unscale_(optimizer)    # 在裁剪梯度前先取消缩放
                # 梯度裁剪，防止梯度爆炸
                total_norm = clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
                scaler.step(optimizer)        # 更新参数
                scaler.update()               # 更新缩放器权重
            else:
                # 3. 反向传播：梯度的“回流”
                # 标准精度反向传播, 传输内容：梯度从 Loss 层出发，穿过检测头、BEV 投影层，最终回到 DSVT 的每一个注意力头和线性层中。
                loss.backward()
                # 梯度裁剪，防止梯度爆炸：在优化器更新权重之前，检查梯度的“大小”（范数）。如果梯度太大了，就按比例把它缩小到指定的范围内。
                total_norm = clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
                # 4. 权重更新：优化器的介入 
                # 操作：优化器根据刚才计算出的梯度，更新模型参数
                optimizer.step()

        accumulated_iter += 1 # 全局累积迭代数自增

        # 计算耗时
        cur_forward_time = time.time() - data_timer
        cur_batch_time = time.time() - end
        end = time.time()

        # 在分布式训练中汇总各显卡的指标平均值
        avg_data_time = commu_utils.average_reduce_value(cur_data_time)
        avg_forward_time = commu_utils.average_reduce_value(cur_forward_time)
        avg_batch_time = commu_utils.average_reduce_value(cur_batch_time)

        # 日志记录与进度条更新 (仅主进程)
        if rank == 0:
            data_time.update(avg_data_time)
            forward_time.update(avg_forward_time)
            batch_time.update(avg_batch_time)
            loss_disp.update(loss.item())
            
            # 更新特定 Head 的 Loss 到显示字典
            if 'hm_loss_head_0' in list(tb_dict.keys()) and 'loc_loss_head_0' in list(tb_dict.keys()):
                hm_loss_disp.update(tb_dict['hm_loss_head_0'])
                loc_loss_disp.update(tb_dict['loc_loss_head_0'])
                disp_dict.update({'loss_hm': f'{hm_loss_disp.avg:.4f}', 'loss_loc': f'{loc_loss_disp.avg:.4f}'})
            
            if 'rcnn_loss_reg' in list(tb_dict.keys()) and 'rcnn_loss_cls' in list(tb_dict.keys()):
                rcnn_cls_loss_disp.update(tb_dict['rcnn_loss_cls'])
                rcnn_reg_loss_disp.update(tb_dict['rcnn_loss_reg'])
                disp_dict.update({'loss_rcnn_cls': f'{rcnn_cls_loss_disp.avg:.4f}', 'loss_rcnn_reg': f'{rcnn_reg_loss_disp.avg:.4f}'})

            # 更新进度条显示的后缀内容
            disp_dict.update({
                'loss': loss_disp.avg, 'lr': cur_lr, 'd_time': f'{data_time.val:.2f}({data_time.avg:.2f})',
                'f_time': f'{forward_time.val:.2f}({forward_time.avg:.2f})', 'b_time': f'{batch_time.val:.2f}({batch_time.avg:.2f})',
                'norm': total_norm.item()
            })

            # 根据设置记录详细日志
            if use_logger_to_record:
                if (accumulated_iter % logger_iter_interval == 0 and cur_it != start_it) or cur_it + 1 == total_it_each_epoch:
                    # 计算剩余估计时间 (ETA)
                    trained_time_past_all = tbar.format_dict['elapsed']
                    second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)
                    remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                    remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)

                    disp_str = ', '.join([f'{key}={val}' for key, val in disp_dict.items() if key != 'lr'])
                    disp_str += f', lr={disp_dict["lr"]}'
                    batch_size = batch.get('batch_size', None)
                    logger.info(f'epoch: {cur_epoch}/{total_epochs}, acc_iter={accumulated_iter}, cur_iter={cur_it}/{total_it_each_epoch}, batch_size={batch_size}, '
                                f'time_cost(epoch): {tbar.format_interval(pbar.format_dict["elapsed"])}/{tbar.format_interval(remaining_second_each_epoch)}, '
                                f'disp: {disp_str}')
                    
                    if show_gpu_stat and accumulated_iter % (3 * logger_iter_interval) == 0:
                        gpu_info = os.popen('gpustat').read()
                        logger.info(gpu_info)
                    
                    # 关键步：重置计数器以记录下一个区间的平均值
                    loss_disp.reset()
                    hm_loss_disp.reset()
                    loc_loss_disp.reset()
                    rcnn_cls_loss_disp.reset()
                    rcnn_reg_loss_disp.reset()
            else:
                pbar.update()
                pbar.set_postfix(dict(total_it=accumulated_iter))
                tbar.set_postfix(disp_dict)

            # 写入 TensorBoard
            if tb_log is not None:
                tb_log.add_scalar('train/loss', loss, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)
            # 5. 数据持久化：从内存到硬盘 (Checkpoint)
            # 每隔固定时间（如 300s）保存一次最新的临时权重，防止断电
            time_past_this_epoch = pbar.format_dict['elapsed']
            if time_past_this_epoch // ckpt_save_time_interval >= ckpt_save_cnt:
                ckpt_name = ckpt_save_dir / 'latest_model'
                save_checkpoint(checkpoint_state(model, optimizer, cur_epoch, accumulated_iter), filename=ckpt_name)
                logger.info(f'Save latest model to {ckpt_name}')
                ckpt_save_cnt += 1

    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(model, optimizer, train_loader, model_func, lr_scheduler, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir, train_sampler=None,
                lr_warmup_scheduler=None, ckpt_save_interval=1, max_ckpt_save_num=50,
                merge_all_iters_to_one_epoch=False,
                use_logger_to_record=False, logger=None, logger_iter_interval=None, ckpt_save_time_interval=None, show_gpu_stat=False, fp16=False, cfg=None):
    """
    全流程模型训练管理函数
    """
    accumulated_iter = start_iter
    augment_disable_flag = False

    # 外层循环：Epoch 迭代
    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)
        # 1. 数据源头：从 DataLoader 到迭代器
        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch) # 保证多卡环境下每一轮数据的随机性不同

            # 选择当前的调度器（考虑预热期 Warmup）
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler
            
            # --- 动态 Hook：训练最后几个 Epoch 时关闭某些数据增强（如 GT Sampling） ---
            hook_config = cfg.get('HOOK', None) 
            if hook_config is not None:
                DisableAugmentationHook = hook_config.get('DisableAugmentationHook', None)
                if DisableAugmentationHook is not None:
                    num_last_epochs = cfg.HOOK.DisableAugmentationHook.NUM_LAST_EPOCHS
                    # 判断是否进入需要关闭增强的 Epoch 阶段
                    if (total_epochs - num_last_epochs) <= cur_epoch and not augment_disable_flag:
                        from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
                        from pathlib import Path
                        DISABLE_AUG_LIST = cfg.HOOK.DisableAugmentationHook.DISABLE_AUG_LIST
                        dataset_cfg = cfg.DATA_CONFIG
                        logger.info(f'Disable augmentations: {DISABLE_AUG_LIST}')
                        # 更新配置并重新创建数据增强器对象
                        dataset_cfg.DATA_AUGMENTOR.DISABLE_AUG_LIST = DISABLE_AUG_LIST
                        new_data_augmentor = DataAugmentor(Path(dataset_cfg.DATA_PATH), dataset_cfg.DATA_AUGMENTOR, cfg.CLASS_NAMES, logger=logger)
                        # 强行替换 dataloader 中的数据增强模块
                        dataloader_iter._dataset.data_augmentor = new_data_augmentor
                        augment_disable_flag = True

            # 进入单轮训练
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter,
                cur_epoch=cur_epoch, total_epochs=total_epochs,
                use_logger_to_record=use_logger_to_record,
                logger=logger, logger_iter_interval=logger_iter_interval,
                ckpt_save_dir=ckpt_save_dir, ckpt_save_time_interval=ckpt_save_time_interval,
                show_gpu_stat=show_gpu_stat,
                fp16=fp16
            )

            # Epoch 结束，保存权重文件
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0 and rank == 0:
                # 管理保存的模型数量，删除最早的多余模型
                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)
                if len(ckpt_list) >= max_ckpt_save_num:
                    for cur_file_idx in range(0, len(ckpt_list) - max_ckpt_save_num + 1):
                        os.remove(ckpt_list[cur_file_idx])

                ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter), filename=ckpt_name,
                )

# --- 辅助工具函数 ---

def model_state_to_cpu(model_state):
    """ 将模型参数转移到 CPU，以便在显存紧张时保存 """
    model_state_cpu = type(model_state)()  # 创建同类型的有序字典
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu

def checkpoint_state(model=None, optimizer=None, epoch=None, it=None):
    """ 封装 Checkpoint 中需要保存的所有信息 """
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            # 分布式模型需要通过 .module 获取真正的 state_dict
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    import pcdet
    return {
        'epoch': epoch, 
        'it': it, 
        'model_state': model_state, 
        'optimizer_state': optim_state, 
        'version': 'pcdet+' + pcdet.__version__
    }

def save_checkpoint(state, filename='checkpoint'):
    """ 执行磁盘写入操作 """
    filename = '{}.pth'.format(filename)
    if torch.__version__ >= '1.4':
        # 使用新的 ZIP 序列化格式保存（PyTorch 1.4+ 推荐）
        torch.save(state, filename, _use_new_zipfile_serialization=False)
    else:
        torch.save(state, filename)