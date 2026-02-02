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
                        default="2",
                        help="gpu num")
    parser.add_argument("--config",
                        type=str,
                        default="config/rgb_diffusion_pose_dinov3_pretrained_da3.yaml",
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
    
    # 视觉受限场景测试参数
    parser.add_argument('--visual_constraint', type=str, default=None,
                        help='Visual constraint scenario for robustness testing. '
                             'Options: low_light_mild, low_light_moderate, low_light_severe, '
                             'occlusion_mild, occlusion_moderate, occlusion_severe, '
                             'combined_moderate, combined_severe, or "normal" for baseline')
    parser.add_argument('--low_light_brightness', type=float, default=None,
                        help='Custom low-light brightness factor (0.0-1.0), overrides preset')
    parser.add_argument('--low_light_gamma', type=float, default=None,
                        help='Custom low-light gamma value (>1 = darker), overrides preset')
    parser.add_argument('--occlusion_ratio', type=float, default=None,
                        help='Custom occlusion ratio (0.0-1.0), overrides preset')
    parser.add_argument('--occlusion_num', type=int, default=None,
                        help='Custom number of occlusion blocks, overrides preset')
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

    # 处理视觉受限场景配置
    visual_constraint_cfg = _build_visual_constraint_config(args, cfg)
    cfg.visual_constraint_cfg = visual_constraint_cfg
    
    # 根据视觉受限场景修改日志文件名
    scenario_suffix = ""
    if visual_constraint_cfg is not None:
        if isinstance(visual_constraint_cfg, str):
            scenario_suffix = f"_{visual_constraint_cfg}"
        elif isinstance(visual_constraint_cfg, dict):
            scenario_suffix = "_custom_visual_constraint"
    
    gorilla.utils.set_cuda_visible_devices(gpu_ids = cfg.gpus)
    logger = get_logger(level_print=logging.INFO, level_save=logging.WARNING, 
                        path_file=log_dir+"/test_epoch" + str(cfg.test_epoch) + scenario_suffix + "_logger.log")

    return logger, cfg


def _build_visual_constraint_config(args, cfg):
    """
    构建视觉受限场景配置
    
    优先级: 命令行参数 > 配置文件
    
    Args:
        args: 命令行参数
        cfg: 配置文件
        
    Returns:
        视觉受限场景配置 (None, str, 或 dict)
    """
    # 首先检查命令行参数
    if args.visual_constraint is not None:
        if args.visual_constraint.lower() == 'normal':
            return None
        
        # 检查是否有自定义参数覆盖
        has_custom_low_light = args.low_light_brightness is not None or args.low_light_gamma is not None
        has_custom_occlusion = args.occlusion_ratio is not None or args.occlusion_num is not None
        
        if has_custom_low_light or has_custom_occlusion:
            # 使用自定义配置
            custom_config = {}
            
            # 暗光配置
            if has_custom_low_light or 'low_light' in args.visual_constraint:
                custom_config['low_light'] = {
                    'enable': True,
                    'brightness_factor': args.low_light_brightness if args.low_light_brightness else 0.3,
                    'gamma': args.low_light_gamma if args.low_light_gamma else 2.0,
                    'noise_level': 0.02
                }
            
            # 遮挡配置
            if has_custom_occlusion or 'occlusion' in args.visual_constraint:
                custom_config['occlusion'] = {
                    'enable': True,
                    'occlusion_ratio': args.occlusion_ratio if args.occlusion_ratio else 0.3,
                    'num_occlusions': args.occlusion_num if args.occlusion_num else 3,
                    'occlusion_type': 'rect',
                    'occlusion_color': (0, 0, 0)
                }
            
            return custom_config
        else:
            # 使用预设场景
            return args.visual_constraint
    
    # 如果命令行未指定，检查配置文件
    if hasattr(cfg.test, 'visual_constraint') and cfg.test.visual_constraint is not None:
        return cfg.test.visual_constraint
    
    return None

if __name__ == "__main__":
    logger, cfg = init()

    logger.warning("************************ Start Logging ************************")
    logger.info(cfg)
    logger.info("using gpu: {}".format(cfg.gpus))

    random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    # 根据视觉受限场景创建不同的输出目录
    visual_constraint_cfg = cfg.get("visual_constraint_cfg", None)
    scenario_suffix = ""
    if visual_constraint_cfg is not None:
        if isinstance(visual_constraint_cfg, str):
            scenario_suffix = f"_{visual_constraint_cfg}"
        elif isinstance(visual_constraint_cfg, dict):
            # 构建简短的场景描述
            parts = []
            if 'low_light' in visual_constraint_cfg and visual_constraint_cfg['low_light'].get('enable', False):
                b = visual_constraint_cfg['low_light'].get('brightness_factor', 0.3)
                parts.append(f"ll{b}")
            if 'occlusion' in visual_constraint_cfg and visual_constraint_cfg['occlusion'].get('enable', False):
                r = visual_constraint_cfg['occlusion'].get('occlusion_ratio', 0.3)
                parts.append(f"occ{r}")
            if parts:
                scenario_suffix = "_" + "_".join(parts)
    
    save_path = os.path.join(cfg.log_dir, 'eval_epoch' + str(cfg.test_epoch) + scenario_suffix)
    if not cfg.only_eval:
        if not os.path.isdir(save_path):
            os.makedirs(save_path, exist_ok=True)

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
        # 获取视觉受限场景配置
        visual_constraint_cfg = cfg.get("visual_constraint_cfg", None)
        if visual_constraint_cfg is not None:
            logger.info(f"=> Visual constraint testing enabled: {visual_constraint_cfg}")
        else:
            logger.info("=> Visual constraint testing disabled (normal scenario)")
        
        # 获取 LOO (Leave-One-Out) 配置
        loo_cfg = cfg.get("leave_one_out", None)
        test_categories = None
        if loo_cfg is not None and loo_cfg.get("enable", False):
            held_out = loo_cfg.get("held_out_category", None)
            if held_out:
                test_categories = held_out if isinstance(held_out, list) else [held_out]
                logger.info(f"[LOO Mode] Testing only on held-out categories: {test_categories}")

        TestingDataset = TestDataset
        dataset = TestingDataset(cfg.test, BASE_DIR, text_cfg=text_condition_cfg, 
                                 visual_constraint_cfg=visual_constraint_cfg,
                                 test_categories=test_categories)
        # TestingCAMERADataset = TestCAMERADataset
        # dataset = TestingCAMERADataset(cfg.test, BASE_DIR, visual_constraint_cfg=visual_constraint_cfg)

        dataloder = torch.utils.data.DataLoader(
                dataset,
                batch_size=1,
                num_workers=8,
                shuffle=False,
                drop_last=False
            )
        test_func(model, dataloder, save_path)

    evaluate(save_path, logger)

