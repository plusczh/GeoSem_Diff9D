import os
import sys
import argparse
import logging
import random

import torch
import gorilla

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'provider'))
sys.path.append(os.path.join(BASE_DIR, 'model'))
sys.path.append(os.path.join(BASE_DIR, 'model', 'pointnet2'))
sys.path.append(os.path.join(BASE_DIR, 'utils'))

from solver import test_func, get_logger
from dataset import TestDataset, TestCAMERADataset
from evaluation_utils import evaluate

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
                        default="config/rgb_diffusion_pose.yaml",
                        help="path to config file")
    parser.add_argument("--test_epoch",
                        type=int,
                        default=-1,
                        help="test epoch")
    parser.add_argument('--mask_label', action='store_true', default=False,
                        help='whether having mask labels of real data')
    parser.add_argument('--only_eval', action='store_true', default=False,
                        help='whether directly evaluating the results')
    parser.add_argument('--text_prompt_file', type=str, default=None,
                        help='optional JSON mapping category names to prompts')
    parser.add_argument('--text_prompt_language', type=str, default=None,
                        help='override prompt language for CLIP text conditioning')
    args_cfg = parser.parse_args()
    return args_cfg

def init():
    args = get_parser()
    exp_name = args.config.split("/")[-1].split(".")[0]
    # if args.test_path is not None:
    #     log_dir = args.test_path
    # else:
    #     log_dir = os.path.join("log", exp_name)

    cfg = gorilla.Config.fromfile(args.config)
    cfg.exp_name = exp_name
    if cfg.test.test_path is not None:
        log_dir = cfg.test.test_path
    else:
        log_dir = os.path.join("log1", exp_name)
    cfg.log_dir = log_dir
    cfg.gpus = args.gpus
    cfg.test_epoch = args.test_epoch
    cfg.mask_label = args.mask_label
    cfg.only_eval = args.only_eval
    if hasattr(cfg, "text_condition"):
        if args.text_prompt_file is not None:
            cfg.text_condition.prompt_overrides = args.text_prompt_file
        if args.text_prompt_language is not None:
            cfg.text_condition.prompt_language = args.text_prompt_language

    gorilla.utils.set_cuda_visible_devices(gpu_ids = cfg.gpus)
    logger = get_logger(level_print=logging.INFO, level_save=logging.WARNING, path_file=log_dir+"/test_epoch" + str(cfg.test_epoch)  + "_logger.log")

    return logger, cfg

if __name__ == "__main__":
    logger, cfg = init()

    logger.warning("************************ Start Logging ************************")
    logger.info(cfg)
    logger.info("using gpu: {}".format(cfg.gpus))

    random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    save_path = os.path.join(cfg.log_dir, 'eval_epoch' + str(cfg.test_epoch))
    if not cfg.only_eval:
        if not os.path.isdir(save_path):
            os.mkdir(save_path)

        # model
        logger.info("=> creating model ...")
        text_condition_cfg = cfg.get("text_condition", None)
        if cfg.model_arch == "diffusion":
            from model.rgb_diffusion_pose import DIFFUSION
            rgb_backbone_cfg = cfg.get("rgb_backbone", None)
            model = DIFFUSION(text_condition_cfg=text_condition_cfg, rgb_backbone_cfg=rgb_backbone_cfg)

        if len(cfg.gpus)>1:
            model = torch.nn.DataParallel(model, range(len(cfg.gpus.split(","))))
        model = model.cuda()

        if cfg.test_epoch == -1: 
            checkpoint = os.path.join(cfg.log_dir, 'best_model.pth')
        else:
            checkpoint = os.path.join(cfg.log_dir, 'epoch_' + str(cfg.test_epoch) + '.pth')
        logger.info("=> loading checkpoint from path: {} ...".format(checkpoint))
        gorilla.solver.load_checkpoint(model=model, filename=checkpoint)

        # data loader

        TestingDataset = TestDataset
        dataset = TestingDataset(cfg.test, BASE_DIR, text_cfg=text_condition_cfg)
        # TestingCAMERADataset = TestCAMERADataset
        # dataset = TestingCAMERADataset(cfg.test, BASE_DIR)

        dataloder = torch.utils.data.DataLoader(
                dataset,
                batch_size=1,
                num_workers=8,
                shuffle=False,
                drop_last=False
            )
        test_func(model, dataloder, save_path)

    evaluate(save_path, logger)

