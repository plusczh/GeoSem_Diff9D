import os
import sys
import argparse

# 在 import torch 之前解析 --gpus 参数并设置环境变量
def _set_gpu_early():
    for i, arg in enumerate(sys.argv):
        if arg == '--gpus' and i + 1 < len(sys.argv):
            os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]
            break
_set_gpu_early()

import logging
import random
import collections
import torch
import gorilla
# from model.diffusion import cosine_beta_schedule

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'provider'))
sys.path.append(os.path.join(BASE_DIR, 'model'))
sys.path.append(os.path.join(BASE_DIR, 'model', 'pointnet2'))
sys.path.append(os.path.join(BASE_DIR, 'utils'))

from solver import Solver, get_logger
from dataset import TrainingDataset

def get_parser():
    parser = argparse.ArgumentParser(
        description="Pose Estimation")

    # pretrain
    parser.add_argument("--gpus",
                        type=str,
                        default="1",
                        help="gpu num")
    parser.add_argument("--config",
                        type=str,
                        default="config/rgb_diffusion_pose_dinov3.yaml",
                        help="path to config file")
    parser.add_argument("--checkpoint_epoch",
                        type=int,
                        default=-1,
                        help="checkpoint epoch")
    args_cfg = parser.parse_args()

    return args_cfg

def init():
    args = get_parser()
    exp_name = args.config.split("/")[-1].split(".")[0]
    log_dir = os.path.join("log1", exp_name)
    if not os.path.isdir("log1"):
        os.makedirs("log1")
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)

    cfg = gorilla.Config.fromfile(args.config)
    cfg.exp_name = exp_name
    cfg.log_dir = log_dir
    cfg.gpus = args.gpus
    cfg.checkpoint_epoch = args.checkpoint_epoch

    logger = get_logger(
        level_print=logging.INFO, level_save=logging.WARNING, path_file=log_dir+"/training_logger.log")
    # GPU 已在 import torch 之前通过环境变量设置

    return logger, cfg


if __name__ == "__main__":
    logger, cfg = init()

    logger.warning(
        "************************ Start Logging ************************")
    logger.info(cfg)
    logger.info("using gpu: {}".format(cfg.gpus))

    random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    # Get model
    logger.info("=> creating model ...")
    text_condition_cfg = cfg.get("text_condition", None)

    if cfg.model_arch == "diffusion":
        from model.rgb_diffusion_pose import DIFFUSION, SupervisedLoss
        rgb_backbone_cfg = cfg.get("rgb_backbone", None)
        model = DIFFUSION(text_condition_cfg=text_condition_cfg, rgb_backbone_cfg=rgb_backbone_cfg)
    else:
        raise Exception('architecture {} not supported yet'.format(cfg.model_arch))


    # 加载预训练模型/checkpoint
    checkpoint_loaded = False
    
    # 优先级1: 配置文件中的预训练模型
    pretrain_cfg = cfg.get("pretrain", None)
    if pretrain_cfg is not None and pretrain_cfg.get("use_pretrain", False):
        checkpoint_path = pretrain_cfg.get("checkpoint_path", "")
        if checkpoint_path and os.path.exists(checkpoint_path):
            logger.info("=> loading pretrained model from {} ...".format(checkpoint_path))
            # 对于微调场景，使用 strict=False 允许部分参数不匹配
            strict_mode = pretrain_cfg.get("strict_load", False)
            checkpoint_file = gorilla.solver.load_checkpoint(
                model=model, 
                filename=checkpoint_path, 
                strict=strict_mode
            )
            logger.info("=> pretrained model loaded successfully (strict={})".format(strict_mode))
            # 对于预训练模型，可以选择是否继承epoch和iter
            if pretrain_cfg.get("resume_training", False):
                start_epoch = checkpoint_file['meta']['epoch']+1
                start_iter = checkpoint_file['meta']['iter']
            else:
                start_epoch = 1
                start_iter = 0
            del checkpoint_file
            checkpoint_loaded = True
        else:
            logger.warning("=> pretrain checkpoint not found at: {}".format(checkpoint_path))
    
    # 优先级2: 命令行参数指定的checkpoint_epoch
    if not checkpoint_loaded and cfg.checkpoint_epoch != -1:
        logger.info("=> loading checkpoint from epoch {} ...".format(cfg.checkpoint_epoch))
        checkpoint = os.path.join(cfg.log_dir, 'epoch_' + str(cfg.checkpoint_epoch) + '.pth')
        checkpoint_file = gorilla.solver.load_checkpoint(model=model, filename=checkpoint)
        start_epoch = checkpoint_file['meta']['epoch']+1
        start_iter = checkpoint_file['meta']['iter']
        del checkpoint_file
        checkpoint_loaded = True
    
    # 如果没有加载任何checkpoint，从头开始训练
    if not checkpoint_loaded:
        start_epoch = 1
        start_iter = 0

    if len(cfg.gpus) > 1:
        model = torch.nn.DataParallel(model, range(len(cfg.gpus.split(","))))
    model = model.cuda()

    # load freezed world enhancer if needed
    if cfg.checkpoint_epoch == -1 and cfg.get("freeze_world_enhancer", False):
        assert cfg.world_enhancer_weights is not None
        checkpoint = torch.load(cfg.world_enhancer_weights, map_location=lambda storage, loc: storage.cuda())
        world_enhancer_dict = collections.OrderedDict()
        for k, v in checkpoint["model"].items():
            if "pts_gt_extractor" in k:
                if len(cfg.gpus) > 1:
                    new_k = k.replace("pts_gt_extractor.", "module.world_enhancer.extractor.")
                else:
                    new_k = k.replace("pts_gt_extractor.", "world_enhancer.extractor.")
                world_enhancer_dict[new_k] = v
        model.load_state_dict(world_enhancer_dict, strict=True)
        # set grads to False
        for name, param in model.named_parameters():
            if "world_enhancer" in name:
                param.requires_grad = False
    count_parameters = sum(gorilla.parameter_count(model).values())
    logger.warning("#Total parameters : {}".format(count_parameters))

    # Get Loss
    loss_syn = SupervisedLoss(cfg).cuda()
    loss_real = SupervisedLoss(cfg).cuda() #!!!!!!!!!!!!!!!!!!!!!!!!
    loss  = {
        "syn": loss_syn,
        "real": loss_real,
    }

    # dataloader
    # data_mode = cfg.get("data_mode", "Camera") #!!!!!!!!!!!!!!!!!
    data_mode = cfg.get("data_mode", "Camera+Real") 
    data_dir = os.path.join(BASE_DIR, 'data')
    RealDataset = TrainingDataset
    SynDataset = TrainingDataset
    
    # 获取 LOO (Leave-One-Out) 配置
    loo_cfg = cfg.get("leave_one_out", None)
    exclude_categories = None
    if loo_cfg is not None and loo_cfg.get("enable", False):
        held_out = loo_cfg.get("held_out_category", None)
        if held_out:
            exclude_categories = held_out if isinstance(held_out, list) else [held_out]
            logger.info(f"[LOO Mode] Training with categories excluded: {exclude_categories}")

    if "Camera" in data_mode:
        syn_dataset = SynDataset(
            cfg.train_dataset, data_dir, 'syn',
            num_img_per_epoch=cfg.num_mini_batch_per_epoch*cfg.train_dataloader.syn_bs,
            use_fill_miss = cfg.train_dataloader.use_fill_miss,
            use_composed_img = cfg.train_dataloader.use_composed_img,
            per_obj=cfg.train_dataloader.per_obj,
            text_cfg=text_condition_cfg,
            exclude_categories=exclude_categories)
        syn_dataloader = torch.utils.data.DataLoader(
            syn_dataset,
            batch_size=cfg.train_dataloader.syn_bs,
            num_workers=cfg.train_dataloader.num_workers,
            shuffle=cfg.train_dataloader.shuffle,
            sampler=None,
            drop_last=cfg.train_dataloader.drop_last,
            pin_memory=cfg.train_dataloader.pin_memory
        )
    else:
        syn_dataloader = None

    if "Real" in data_mode:
        data_type = 'real_withLabel'

        real_dataset = RealDataset(
            cfg.train_dataset, data_dir, data_type,
            num_img_per_epoch=cfg.num_mini_batch_per_epoch*cfg.train_dataloader.real_bs,
            use_fill_miss = cfg.train_dataloader.use_fill_miss,
            use_composed_img = cfg.train_dataloader.use_composed_img,
            per_obj=cfg.train_dataloader.per_obj,
            text_cfg=text_condition_cfg,
            exclude_categories=exclude_categories)
        real_dataloader = torch.utils.data.DataLoader(
            real_dataset,
            batch_size=cfg.train_dataloader.real_bs,
            num_workers=cfg.train_dataloader.num_workers,
            shuffle=cfg.train_dataloader.shuffle,
            sampler=None,
            drop_last=cfg.train_dataloader.drop_last,
            pin_memory=cfg.train_dataloader.pin_memory
        )
    else:
        real_dataloader = None

    dataloaders = {
        "syn": syn_dataloader,
        "real": real_dataloader,
    }

    # [Validation] Add TestDataset for evaluation
    if True: # Always add eval dataloader for now
        from dataset import TestDataset
        # LOO模式：测试时只测试留出的类别
        test_categories = None
        if loo_cfg is not None and loo_cfg.get("enable", False):
            held_out = loo_cfg.get("held_out_category", None)
            if held_out:
                test_categories = held_out if isinstance(held_out, list) else [held_out]
                logger.info(f"[LOO Mode] Validation will only test held-out categories: {test_categories}")
        
        test_dataset = TestDataset(cfg.test, BASE_DIR, text_cfg=text_condition_cfg,
                                   test_categories=test_categories)
        eval_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=cfg.train_dataloader.num_workers,
            shuffle=False,
            drop_last=False
        )
        dataloaders["eval"] = eval_dataloader
    
    # solver
    Trainer = Solver(model=model, data_mode=data_mode, loss=loss,
                     dataloaders=dataloaders,
                     logger=logger,
                     cfg=cfg,
                     start_epoch=start_epoch,
                     start_iter=start_iter)
    Trainer.solve()

    logger.info('\nFinish!\n')
