import os
import time
import logging
from tqdm import tqdm
import pickle as cPickle
import numpy as np
import torch
import torch.optim as optim
import numpy as np
import gorilla
from tensorboardX import SummaryWriter
from common_utils import write_obj
from scheduler import BNMomentumScheduler #, CyclicLR
import torch.nn.functional as F
from evaluation_utils import compute_3d_matches_for_each_gt
from vis_utils import draw_detections

class Solver(gorilla.solver.BaseSolver):
    def __init__(self, model, data_mode, loss, dataloaders, logger, cfg, start_epoch=1, start_iter=0):
        super(Solver, self).__init__(
            model=model,
            dataloaders=dataloaders,
            cfg=cfg,
            logger=logger,
        )
        self.loss = loss
        self.data_mode = data_mode
        self.logger.propagate = 0

        tb_writer_ = tools_writer(
            dir_project=cfg.log_dir, num_counter=2, get_sum=False)
        tb_writer_.writer = self.tb_writer
        self.tb_writer = tb_writer_

        self.per_val = cfg.per_val
        self.per_write = cfg.per_write
        self.epoch = start_epoch
        self.iter = start_iter
        self.best_val_metric = -1.0 # Initialize best metric tracking
        
        # 配置优化器参数
        params = filter(lambda p: p.requires_grad, self.model.parameters()) if cfg.get("freeze_world_enhancer", False) else self.model.parameters()
        
        # 获取优化器类型，兼容 "type" 和 "name" 两种配置方式，默认为 Adam
        optimizer_type = cfg.optimizer.get("type", cfg.optimizer.get("name", "Adam")).lower()
        lr = cfg.optimizer.lr
        weight_decay = cfg.optimizer.get("weight_decay", 0.0)
        
        # 根据配置选择优化器
        if optimizer_type == "adam":
            # Adam 优化器
            betas = cfg.optimizer.get("betas", (0.9, 0.999))
            eps = cfg.optimizer.get("eps", 1e-8)
            self.optimizer = optim.Adam(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            self.logger.info(f"Using Adam optimizer: lr={lr}, betas={betas}, eps={eps}, weight_decay={weight_decay}")
        
        elif optimizer_type == "adamw":
            # AdamW 优化器（带权重衰减修正）
            betas = cfg.optimizer.get("betas", (0.9, 0.999))
            eps = cfg.optimizer.get("eps", 1e-8)
            self.optimizer = optim.AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            self.logger.info(f"Using AdamW optimizer: lr={lr}, betas={betas}, eps={eps}, weight_decay={weight_decay}")
        
        elif optimizer_type == "sgd":
            # SGD 优化器
            momentum = cfg.optimizer.get("momentum", 0.9)
            dampening = cfg.optimizer.get("dampening", 0)
            nesterov = cfg.optimizer.get("nesterov", False)
            self.optimizer = optim.SGD(params, lr=lr, momentum=momentum, dampening=dampening, 
                                      weight_decay=weight_decay, nesterov=nesterov)
            self.logger.info(f"Using SGD optimizer: lr={lr}, momentum={momentum}, nesterov={nesterov}, weight_decay={weight_decay}")
        
        elif optimizer_type == "rmsprop":
            # RMSprop 优化器
            alpha = cfg.optimizer.get("alpha", 0.99)
            eps = cfg.optimizer.get("eps", 1e-8)
            momentum = cfg.optimizer.get("momentum", 0)
            self.optimizer = optim.RMSprop(params, lr=lr, alpha=alpha, eps=eps, 
                                          weight_decay=weight_decay, momentum=momentum)
            self.logger.info(f"Using RMSprop optimizer: lr={lr}, alpha={alpha}, momentum={momentum}, weight_decay={weight_decay}")
        
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}. Supported types: adam, adamw, sgd, rmsprop")

        # self.lr_scheduler = optim.lr_scheduler.CyclicLR(self.optimizer, base_lr=1e-6, max_lr=1e-4,
        #                                     step_size_up=cfg.max_epoch * cfg.num_mini_batch_per_epoch // 200, mode='triangular', cycle_momentum=False)
        
        # Fine-tuning 优化的学习率调度器
        total_steps = cfg.max_epoch * cfg.num_mini_batch_per_epoch
        
        # 从配置中获取warmup和最小学习率设置
        # warmup_epochs: warmup的epoch数 (默认5个epoch，微调时可适当减少)
        warmup_epochs = cfg.get('warmup_epochs', 5)
        warmup_steps = cfg.num_mini_batch_per_epoch * warmup_epochs
        
        # min_lr_ratio: 最小学习率占base_lr的比例 (默认0.01，即最小为base_lr的1%)
        # 例如：base_lr=1e-4, min_lr_ratio=0.01 → 最小学习率=1e-6
        min_lr_ratio = cfg.get('min_lr_ratio', 0.01)
        
        # 创建warmup + cosine衰减的学习率调度器
        from torch.optim.lr_scheduler import LambdaLR
        
        self.logger.info(f"Learning rate schedule: warmup_steps={warmup_steps} ({warmup_epochs} epochs), "
                        f"min_lr_ratio={min_lr_ratio} (min_lr={lr*min_lr_ratio:.2e})")
        
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Warmup阶段：从min_lr_ratio线性增长到1.0
                # 修复：除以(warmup_steps-1)确保最后一步正好是1.0
                if warmup_steps == 1:
                    return 1.0
                warmup_factor = min_lr_ratio + (1.0 - min_lr_ratio) * float(current_step) / float(warmup_steps - 1)
                return min(warmup_factor, 1.0)  # 确保不超过1.0
            else:
                # 标准Cosine Annealing: 从1.0平滑降低到min_lr_ratio
                # 公式: min + 0.5 * (max - min) * (1 + cos(π * progress))
                progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cosine_factor = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + np.cos(np.pi * progress))
                return max(cosine_factor, min_lr_ratio)  # 确保不低于最小值
        
        # 关键修复：设置last_epoch，确保从正确的步数开始
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda, last_epoch=self.iter - 1)


        bnm_lmbd = lambda it: max(cfg.bn.bn_momentum*cfg.bn.bn_decay**(int(it / cfg.bn.decay_step)), cfg.bn.bnm_clip)
        self.bnm_scheduler = BNMomentumScheduler(self.model, bn_lambda=bnm_lmbd, last_epoch=self.iter)

    def solve(self):
        while self.epoch <= self.cfg.max_epoch:
            self.logger.info('\nEpoch {} :'.format(self.epoch))

            end = time.time()
            dict_info_train = self.train()
            train_time = time.time()-end

            dict_info = {'train_time(min)': train_time/60.0}
            for key, value in dict_info_train.items():
                if 'loss' in key:
                    dict_info['train_'+key] = value
            
            # 添加当前学习率到epoch总结
            current_lr = self.optimizer.param_groups[0]['lr']
            dict_info['learning_rate'] = current_lr

            if self.epoch % 50 == 0:
                ckpt_path = os.path.join(
                    self.cfg.log_dir, 'epoch_' + str(self.epoch) + '.pth')
                gorilla.solver.save_checkpoint(
                    model=self.model, filename=ckpt_path, optimizer=self.optimizer, meta={'iter': self.iter, "epoch": self.epoch})

            # [Validation] Evaluate on test set
            if self.epoch % self.per_val == 0 and "eval" in self.dataloaders:
                self.logger.info('\nEvaluating on Epoch {} ...'.format(self.epoch))
                dict_info_eval = self.evaluate()
                
                # Log evaluation metrics
                prefix = 'Eval Epoch {} - '.format(self.epoch)
                write_info = self.get_logger_info(prefix, dict_info=dict_info_eval)
                self.logger.warning(write_info)
                
                # Write evaluation metrics to TensorBoard with current epoch as step
                if self.tb_writer.writer is not None:
                    for key, value in dict_info_eval.items():
                        self.tb_writer.writer.add_scalar(f'eval_{key}', float(value), self.epoch)
                    self.tb_writer.writer.flush()  # Ensure data is written immediately

            # if self.epoch % 100 == 0:
            #     self.lr_scheduler = optim.lr_scheduler.CyclicLR(self.optimizer, base_lr=0.8 ** (self.epoch/100) * 1e-6, max_lr=0.8 ** (self.epoch/100) * 1e-4, step_size_up=1000 * 2000 // 200, mode='triangular', cycle_momentum=False)

            prefix = 'Epoch {} - '.format(self.epoch)
            write_info = self.get_logger_info(prefix, dict_info=dict_info)
            self.logger.warning(write_info)
            self.epoch += 1
    
    def train(self):
        mode = 'train'
        self.model.train()
        end = time.time()
        
        # 在每个epoch开始时清理一次内存
        torch.cuda.empty_cache()
        import gc
        gc.collect()

        # 根据 data_mode 选择训练模式
        has_syn = self.dataloaders["syn"] is not None
        has_real = self.dataloaders["real"] is not None

        if has_syn:
            self.dataloaders["syn"].dataset.reset()
        if has_real:
            self.dataloaders["real"].dataset.reset()

        i = 0

        # 根据可用的 dataloader 选择迭代方式
        if has_syn and has_real:
            # Camera+Real 模式：同时使用两种数据
            data_iterator = zip(self.dataloaders["syn"], self.dataloaders["real"])
            primary_loader = self.dataloaders["syn"]
        elif has_syn:
            # Camera 模式：只使用合成数据
            data_iterator = ((syn_data, None) for syn_data in self.dataloaders["syn"])
            primary_loader = self.dataloaders["syn"]
        elif has_real:
            # Real 模式：只使用真实数据
            data_iterator = ((None, real_data) for real_data in self.dataloaders["real"])
            primary_loader = self.dataloaders["real"]
        else:
            raise ValueError("No dataloader available for training!")

        for syn_data, real_data in data_iterator:
            data_time = time.time()-end

            self.optimizer.zero_grad()
            loss, dict_info_step = self.step(syn_data, real_data, mode)
            forward_time = time.time()-end-data_time

            loss.backward()
            self.optimizer.step()
            backward_time = time.time() - end - forward_time-data_time
            
            # 关键修复：scheduler.step() 必须在 optimizer.step() 之后调用
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if self.bnm_scheduler is not None:
                self.bnm_scheduler.step(self.iter)

            dict_info_step.update({
                'T_data': data_time,
                'T_forward': forward_time,
                'T_backward': backward_time,
            })

            self.log_buffer.update(dict_info_step)
            
            # Free memory periodically to prevent cache buildup
            if i % 100 == 0:  # 每50次迭代清理一次，更频繁
                torch.cuda.empty_cache()
                # 清理Python的内存碎片
                import gc
                gc.collect()

            if i % self.per_write == 0:
                # ipdb.set_trace()
                self.log_buffer.average(self.per_write)
                prefix = '[{}/{}][{}/{}][{}] Train - '.format(
                    self.epoch, self.cfg.max_epoch, i, len(primary_loader), self.iter)
                write_info = self.get_logger_info(
                    prefix, dict_info=self.log_buffer._output)
                self.logger.info(write_info)
                self.write_summary(self.log_buffer._output, mode)
            end = time.time()

            self.iter += 1
            i+=1

        dict_info_epoch = self.log_buffer.avg
        self.log_buffer.clear()

        return dict_info_epoch
    
    

    # sys
    # def train(self):
    #     mode = 'train'
    #     self.model.train()
    #     end = time.time()

    #     self.dataloaders["syn"].dataset.reset()

    #     i=0

    #     for syn_data in self.dataloaders["syn"]:
    #         data_time = time.time()-end

    #         if self.lr_scheduler is not None:
    #             self.lr_scheduler.step(self.iter)

    #         if self.bnm_scheduler is not None:
    #             self.bnm_scheduler.step(self.iter)

    #         self.optimizer.zero_grad()
    #         loss, dict_info_step = self.step(syn_data, mode)
    #         forward_time = time.time()-end-data_time

    #         loss.backward()
    #         self.optimizer.step()
    #         backward_time = time.time() - end - forward_time-data_time

    #         dict_info_step.update({
    #             'T_data': data_time,
    #             'T_forward': forward_time,
    #             'T_backward': backward_time,
    #         })
    #         self.log_buffer.update(dict_info_step)

    #         if i % self.per_write == 0:
    #             # ipdb.set_trace()
    #             self.log_buffer.average(self.per_write)
    #             prefix = '[{}/{}][{}/{}][{}] Train - '.format(
    #                 self.epoch, self.cfg.max_epoch, i, len(self.dataloaders["syn"]), self.iter)
    #             write_info = self.get_logger_info(
    #                 prefix, dict_info=self.log_buffer._output)
    #             self.logger.info(write_info)
    #             self.write_summary(self.log_buffer._output, mode)
    #         end = time.time()

    #         self.iter += 1
    #         i+=1

    #     dict_info_epoch = self.log_buffer.avg
    #     self.log_buffer.clear()

    #     return dict_info_epoch




    def evaluate(self):
        mode = 'eval'
        self.model.eval()
        
        # Import the same loss function used in training
        from model.losses import PoseDis
        
        # Get loss weights from config (same as training)
        # These should match the weights in SupervisedLoss
        weight_r = self.cfg.loss.get('gamma1', 1.0)
        weight_t = self.cfg.loss.get('gamma2', 10.0)
        weight_s = self.cfg.loss.get('gamma3', 1.0)
        
        # Calculate validation loss on eval dataset
        # In eval mode, model outputs final predictions (not deltas like in training)
        # So we compute: PoseDis(pred_s, pred_t, pred_R, gt_s, gt_t, gt_R)
        # This uses the SAME metric as training, just comparing final outputs instead of deltas
        val_losses = []
        
        with torch.no_grad():
            for i, data in enumerate(tqdm(self.dataloaders["eval"], desc="Computing Val Loss")):
                if 'rgb' not in data: 
                    continue
                
                inputs = {
                    'rgb': data['rgb'][0].cuda(),
                    'pts': data['pts'][0].cuda(),
                    'category_label': data['category_label'][0].cuda(),
                }
                if 'text_emb' in data:
                    inputs['text_emb'] = data['text_emb'][0].cuda()
                
                # Model forward (outputs final predictions in eval mode)
                end_points = self.model(inputs)
                
                pred_t = end_points['pred_translation']  # (N, 3)
                pred_R = end_points['pred_rotation']  # (N, 3, 3)
                pred_s = end_points['pred_size']  # (N, 3)
                
                # GT handling - TestDataset provides 'gt_RTs' (N, 4, 4) and 'gt_scales' (N, 3)
                # Convert to the format expected by PoseDis
                gt_RTs = data['gt_RTs'][0].cuda()  # (N_gt, 4, 4)
                gt_scales = data['gt_scales'][0].cuda()  # (N_gt, 3)
                
                # For validation loss monitoring, match predictions to GT by order
                # (In full evaluation, matching is done by IoU, but for loss it's OK to use order)
                n_instances = min(pred_t.shape[0], gt_RTs.shape[0])
                
                if n_instances > 0:
                    # Extract GT components
                    gt_t = gt_RTs[:n_instances, :3, 3]  # (N, 3)
                    gt_R = gt_RTs[:n_instances, :3, :3]  # (N, 3, 3)
                    gt_s = gt_scales[:n_instances]  # (N, 3)
                    
                    # Normalize GT rotation matrix (remove scale component)
                    scale_norms = torch.norm(gt_s, dim=1, keepdim=True).unsqueeze(2)  # (N, 1, 1)
                    gt_R_normalized = gt_R / scale_norms
                    gt_s_normalized = gt_s / torch.norm(gt_s, dim=1, keepdim=True)
                    
                    # Use the same PoseDis function as training with same weights
                    loss = PoseDis(
                        pred_s[:n_instances], pred_t[:n_instances], pred_R[:n_instances],
                        gt_s_normalized, gt_t[:n_instances], gt_R_normalized,
                        weight_r=weight_r, weight_t=weight_t, weight_s=weight_s
                    )
                    val_losses.append(loss.item())

        # Calculate average validation loss (same computation as training loss)
        val_loss = np.mean(val_losses) if val_losses else 0.0
        
        self.logger.info(f"Validation Loss: {val_loss:.5f} (using PoseDis with weights: R={weight_r}, T={weight_t}, S={weight_s})")

        # Run standard test function for detailed evaluation
        temp_save_path = os.path.join(self.cfg.log_dir, f'eval_temp_epoch_{self.epoch}')
        if not os.path.exists(temp_save_path):
            os.makedirs(temp_save_path)
            
        from solver import test_func
        test_func(self.model, self.dataloaders["eval"], temp_save_path)
        
        # Run evaluation
        from evaluation_utils import evaluate
        iou_3d_aps, pose_aps = evaluate(temp_save_path, self.logger)
        
        # Calculate metric for best model selection using 10 degree, 10cm
        # pose_aps shape: (num_classes+1, num_degree_thres, num_shift_thres)
        # degree_thres_list = list(range(0, 61, 1)), so 10 degree is index 10
        # shift_thres_list = [i / 2 for i in range(21)], so 10cm is index 20
        current_metric = pose_aps[-1, 10, 20] * 100  # Convert to percentage
        
        if current_metric > self.best_val_metric:
            self.best_val_metric = current_metric
            self.logger.warning(f"New best model found! 10 degree, 10cm: {self.best_val_metric:.2f}")
            best_ckpt_path = os.path.join(self.cfg.log_dir, 'best_model.pth')
            gorilla.solver.save_checkpoint(
                model=self.model, filename=best_ckpt_path, optimizer=self.optimizer, 
                meta={'iter': self.iter, "epoch": self.epoch, "best_val_metric": self.best_val_metric})
        
        # Clean up temp files to prevent cache growth
        import shutil
        try:
            shutil.rmtree(temp_save_path)
            self.logger.info(f"Cleaned up temporary evaluation files at {temp_save_path}")
        except Exception as e:
            self.logger.warning(f"Failed to clean up temp files: {e}")
        
        # Return metrics for logging and TensorBoard
        return {
            'loss_val': val_loss,
            'pose_10deg_10cm': current_metric
        }

        # for i, data in enumerate(self.dataloaders["eval"]):
        #     with torch.no_grad():
        #         _, dict_info_step = self.step(data, mode)
        #         self.log_buffer.update(dict_info_step)
        #         if i % self.per_write == 0:
        #             self.log_buffer.average(self.per_write)
        #             prefix = '[{}/{}][{}/{}] Test - '.format(
        #                 self.epoch, self.cfg.max_epoch, i, len(self.dataloaders["eval"]))
        #             write_info = self.get_logger_info(
        #                 prefix, dict_info=self.log_buffer._output)
        #             self.logger.info(write_info)
        #             self.write_summary(self.log_buffer._output, mode)
        # dict_info_epoch = self.log_buffer.avg
        # self.log_buffer.clear()
        # return dict_info_epoch




    def step(self, syn_data, real_data, mode):
        torch.cuda.synchronize()
        
        has_syn = syn_data is not None
        has_real = real_data is not None

        if has_syn and has_real:
            # Camera+Real 模式
            b1 = syn_data['rgb'].size(0)
            b2 = real_data['rgb'].size(0)

            for key in syn_data:
                syn_data[key] = syn_data[key].cuda()
            for key in real_data:
                real_data[key] = real_data[key].cuda()

            data = {
                'rgb': torch.cat([syn_data['rgb'], real_data['rgb']], dim=0),
                'pts': torch.cat([syn_data['pts'], real_data['pts']], dim=0),
                'choose': torch.cat([syn_data['choose'], real_data['choose']], dim=0),
                'category_label': torch.cat([syn_data['category_label'], real_data['category_label']], dim=0),
                'model':  torch.cat([syn_data['model'], real_data['model']], dim=0),
                'sym_info': torch.cat([syn_data['sym_info'], real_data['sym_info']], dim=0),
                'gt_R': torch.cat([syn_data['rotation_label'], real_data['rotation_label']], dim=0),
                'gt_t': torch.cat([syn_data['translation_label'], real_data['translation_label']], dim=0),
                'gt_s': torch.cat([syn_data['size_label'], real_data['size_label']], dim=0),
                'qo': torch.cat([syn_data['qo'], real_data['qo']], dim=0),
            }
            if 'text_emb' in syn_data or 'text_emb' in real_data:
                text_list = []
                if 'text_emb' in syn_data:
                    text_list.append(syn_data['text_emb'])
                if 'text_emb' in real_data:
                    text_list.append(real_data['text_emb'])
                data['text_emb'] = torch.cat(text_list, dim=0)
            end_points = self.model(data)

            for key in end_points:
                syn_data[key] = end_points[key][0:b1]
                real_data[key] = end_points[key][b1:]

            loss_syn = self.loss['syn'](syn_data) 
            loss_real = self.loss['real'](real_data)
            loss_all = (loss_syn * b1 + loss_real * b2) / (b1+b2)

            dict_info = {
                'loss_all': float(loss_all.item()),
                'loss_syn': float(loss_syn.item()),
                'loss_real': float(loss_real.item())
            }

        elif has_syn:
            # Camera 模式：只使用合成数据
            b1 = syn_data['rgb'].size(0)

            for key in syn_data:
                syn_data[key] = syn_data[key].cuda()

            data = {
                'rgb': syn_data['rgb'],
                'pts': syn_data['pts'],
                'choose': syn_data['choose'],
                'category_label': syn_data['category_label'],
                'model': syn_data['model'],
                'sym_info': syn_data['sym_info'],
                'gt_R': syn_data['rotation_label'],
                'gt_t': syn_data['translation_label'],
                'gt_s': syn_data['size_label'],
                'qo': syn_data['qo'],
            }
            if 'text_emb' in syn_data:
                data['text_emb'] = syn_data['text_emb']
            end_points = self.model(data)

            for key in end_points:
                syn_data[key] = end_points[key]

            loss_syn = self.loss['syn'](syn_data)
            loss_all = loss_syn

            dict_info = {
                'loss_all': float(loss_all.item()),
                'loss_syn': float(loss_syn.item()),
            }

        elif has_real:
            # Real 模式：只使用真实数据
            b2 = real_data['rgb'].size(0)

            for key in real_data:
                real_data[key] = real_data[key].cuda()

            data = {
                'rgb': real_data['rgb'],
                'pts': real_data['pts'],
                'choose': real_data['choose'],
                'category_label': real_data['category_label'],
                'model': real_data['model'],
                'sym_info': real_data['sym_info'],
                'gt_R': real_data['rotation_label'],
                'gt_t': real_data['translation_label'],
                'gt_s': real_data['size_label'],
                'qo': real_data['qo'],
            }
            if 'text_emb' in real_data:
                data['text_emb'] = real_data['text_emb']
            end_points = self.model(data)

            for key in end_points:
                real_data[key] = end_points[key]

            loss_real = self.loss['real'](real_data)
            loss_all = loss_real

            dict_info = {
                'loss_all': float(loss_all.item()),
                'loss_real': float(loss_real.item()),
            }
        else:
            raise ValueError("No data available for training step!")

        if mode == 'train':
            # 直接从optimizer获取当前实际学习率（最可靠的方法）
            dict_info['lr'] = self.optimizer.param_groups[0]['lr']

        return loss_all, dict_info


    # sys
    # def step(self, syn_data, mode):
    #     torch.cuda.synchronize()
    #     b1 = syn_data['rgb'].size(0)

    #     for key in syn_data:
    #         syn_data[key] = syn_data[key].cuda()

    #     data = {
    #         'rgb': syn_data['rgb'],
    #         # 'rgb1': syn_data['rgb1'],
    #         'pts': syn_data['pts'],
    #         'choose': syn_data['choose'],
    #         'category_label': syn_data['category_label'],
    #         'model': syn_data['model'],
    #         'sym_info': syn_data['sym_info'],
    #         'gt_R': syn_data['rotation_label'],
    #         'gt_t': syn_data['translation_label'],
    #         'gt_s': syn_data['size_label'],
    #         'qo': syn_data['qo'],
    #     }
    #     end_points = self.model(data)

    #     for key in end_points:
    #         syn_data[key] = end_points[key][0:b1]

    #     loss_syn = self.loss['syn'](syn_data) # actually is supervised !!!!!!

    #     loss_all = loss_syn

    #     dict_info = {
    #         'loss_all': float(loss_all.item()),
    #         'loss_syn': float(loss_syn.item()),
    #     }

    #     if mode == 'train':
    #         dict_info['lr'] = self.lr_scheduler.get_lr()[0]
    #         # x = self.lr_scheduler.get_last_lr()
    #         # x = x[0]
    #         # dict_info['lr'] = x

    #     return loss_all, dict_info





    def get_logger_info(self, prefix, dict_info):
        info = prefix
        for key, value in dict_info.items():
            if 'T_' in key:
                # 时间类指标：3位小数
                info = info + '{}: {:.3f}\t'.format(key, value)
            elif 'lr' in key or 'learning_rate' in key:
                # 学习率：8位小数，便于观察细微变化
                info = info + '{}: {:.8f}\t'.format(key, value)
            else:
                # 其他指标（loss等）：5位小数
                info = info + '{}: {:.5f}\t'.format(key, value)

        return info

    def write_summary(self, dict_info, mode):
        keys = list(dict_info.keys())
        values = list(dict_info.values())
        if mode == "train":
            self.tb_writer.update_scalar(
                list_name=keys, list_value=values, index_counter=0, prefix="train_")
        elif mode == "eval":
            self.tb_writer.update_scalar(
                list_name=keys, list_value=values, index_counter=1, prefix="eval_")
        else:
            assert False


def test_func(model, dataloder, save_path):
    model.eval()
    with tqdm(total=len(dataloder)) as t:
        for i, data in enumerate(dataloder):
            path = dataloder.dataset.result_pkl_list[i]
            result = {}
            # save
            result['gt_class_ids'] = data['gt_class_ids'][0].numpy()

            result['gt_bboxes'] = data['gt_bboxes'][0].numpy()
            result['gt_RTs'] = data['gt_RTs'][0].numpy()

            result['gt_scales'] = data['gt_scales'][0].numpy()
            result['gt_handle_visibility'] = data['gt_handle_visibility'][0].numpy()
            
            result['pred_class_ids'] = data['pred_class_ids'][0].numpy()
            result['pred_bboxes'] = data['pred_bboxes'][0].numpy()
            result['pred_scores'] = data['pred_scores'][0].numpy()

            if 'rgb' in  data.keys():

                inputs = {
                    'rgb': data['rgb'][0].cuda(),
                    'pts': data['pts'][0].cuda(),
                    # 'choose': data['choose'][0].cuda(),
                    'category_label': data['category_label'][0].cuda(),
                }
                if 'text_emb' in data:
                    inputs['text_emb'] = data['text_emb'][0].cuda()
                end_points = model(inputs)
                # start_time1 = time.time()
                # end_points = model(inputs)
                # end_time1 = time.time()
                # print('FPS : {}'.format(end_time1 - start_time1))

                pred_translation = end_points['pred_translation']
                pred_size = end_points['pred_size']
                pred_scale = torch.norm(pred_size, dim=1, keepdim=True)
                pred_size = pred_size / pred_scale
                pred_rotation = end_points['pred_rotation']

                num_instance = pred_rotation.size(0)
                pred_RTs =torch.eye(4).unsqueeze(0).repeat(num_instance, 1, 1).float().to(pred_rotation.device)
                pred_RTs[:, :3, 3] = pred_translation
                pred_RTs[:, :3, :3] = pred_rotation * pred_scale.unsqueeze(2)
                pred_scales = pred_size

                result['pred_RTs'] = pred_RTs.detach().cpu().numpy()
                result['pred_scales'] = pred_scales.detach().cpu().numpy()
                
                with open(os.path.join(save_path, path.split('/')[-1]), 'wb') as f:
                    cPickle.dump(result, f)

                # ########## vis box ###############
                # iou_cls_gt_match, iou_pred_indices = compute_3d_matches_for_each_gt(result['gt_class_ids'], result['gt_bboxes'], result['gt_scales'], result['gt_handle_visibility'], synset_names,
                #                                                                     cls_pred_bboxes, cls_pred_class_ids, cls_pred_scores, cls_pred_RTs, cls_pred_scales,
                #                                                                     iou_thres_list)
                draw_box_to_image(data, result, "real", i)

            else:
                import numpy as np
                ninstance = data['pred_class_ids'][0].numpy().shape[0]
                result['pred_RTs'] = np.zeros((ninstance, 4, 4))
                result['pred_RTs'][:, :3, :3] = np.diag(np.ones(3))
                result['pred_scales'] = np.ones((ninstance, 3))

            t.set_description(
                "Test [{}/{}][{}]: ".format(i+1, len(dataloder), num_instance)
            )

            t.update(1)


def draw_box_to_image(data, result,  data_name, img_id):
    synset_names = ['BG',  # 0
                    'bottle',  # 1
                    'bowl',  # 2
                    'camera',  # 3
                    'can',  # 4
                    'laptop',  # 5
                    'mug']  # 6
    intrinsics = np.array([[591.0125, 0, 322.525], [0, 590.16775, 244.11084], [0, 0, 1]])

    out_dir = "/mnt/HDD2/lj/MonoDiff9D/log1/vis_real/"

    img = data['ori_img'][0].numpy()
    gt_class_ids = result['gt_class_ids']
    gt_bboxes = result['gt_bboxes']
    gt_RTs = result['gt_RTs']
    gt_scales = result['gt_scales']
    gt_handle_visibility = result['gt_handle_visibility']
    pred_class_ids = result['pred_class_ids']
    pred_bboxes = result['pred_bboxes']
    pred_scores = result['pred_scores']

    pred_RTs = result['pred_RTs']
    pred_scales = result['pred_scales']


    iou_cls_gt_match, iou_pred_indices = compute_3d_matches_for_each_gt(gt_class_ids, gt_RTs, gt_scales, gt_handle_visibility, synset_names,
                                                                        pred_bboxes, pred_class_ids, pred_scores, pred_RTs, pred_scales)

    pred_class_ids = pred_class_ids[iou_pred_indices]
    pred_RTs = pred_RTs[iou_pred_indices]
    pred_scores = pred_scores[iou_pred_indices]
    pred_bboxes = pred_bboxes[iou_pred_indices]

    pred_RTs = pred_RTs[iou_cls_gt_match]
    pred_scales = pred_scales[iou_cls_gt_match]
    pred_class_ids = pred_class_ids[iou_cls_gt_match]

    draw_detections(img, out_dir, "real", img_id, intrinsics, pred_RTs, pred_scales, pred_class_ids,
                    gt_RTs, gt_scales, gt_class_ids, None, None, None, draw_gt=True, draw_nocs=False)



class tools_writer():
    def __init__(self, dir_project, num_counter, get_sum):
        if not os.path.isdir(dir_project):
            os.makedirs(dir_project)
        if get_sum:
            writer = SummaryWriter(dir_project)
        else:
            writer = None
        self.writer = writer
        self.num_counter = num_counter
        self.list_couter = []
        for i in range(num_counter):
            self.list_couter.append(0)

    def update_scalar(self, list_name, list_value, index_counter, prefix):
        for name, value in zip(list_name, list_value):
            self.writer.add_scalar(prefix+name, float(value), self.list_couter[index_counter])

        self.list_couter[index_counter] += 1

    def refresh(self):
        for i in range(self.num_counter):
            self.list_couter[i] = 0


def get_logger(level_print, level_save, path_file, name_logger = "logger"):
    # level: logging.INFO / logging.WARN
    logger = logging.getLogger(name_logger)
    logger.setLevel(level = logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    # set file handler
    handler_file = logging.FileHandler(path_file)
    handler_file.setLevel(level_save)
    handler_file.setFormatter(formatter)
    logger.addHandler(handler_file)
    # set console holder
    handler_view = logging.StreamHandler()
    handler_view.setFormatter(formatter)
    handler_view.setLevel(level_print)
    logger.addHandler(handler_view)
    return logger
