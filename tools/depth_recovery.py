import math
import os
import itertools
from functools import partial
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn.functional as F

import urllib

import mmcv
import mmengine
# from mmcv.run
from mmengine.runner import load_checkpoint
from dinov2_main.dinov2.eval.depth.models import build_depther
import matplotlib
from torchvision import transforms
import urllib
from PIL import Image
import numpy as np
import time



def render_depth(values, colormap_name="magma_r") -> Image:
    min_value, max_value = values.min(), values.max()
    normalized_values = (values - min_value) / (max_value - min_value)

    colormap = matplotlib.colormaps[colormap_name]
    colors = colormap(normalized_values, bytes=True) # ((1)xhxwx4)
    colors = colors[:, :, :3] # Discard alpha component
    return Image.fromarray(colors)



class CenterPadding(torch.nn.Module):
    def __init__(self, multiple):
        super().__init__()
        self.multiple = multiple

    def _get_pad(self, size):
        new_size = math.ceil(size / self.multiple) * self.multiple
        pad_size = new_size - size
        pad_size_left = pad_size // 2
        pad_size_right = pad_size - pad_size_left
        return pad_size_left, pad_size_right

    @torch.inference_mode()
    def forward(self, x):
        pads = list(itertools.chain.from_iterable(self._get_pad(m) for m in x.shape[:1:-1]))
        output = F.pad(x, pads)
        return output


def create_depther(cfg, backbone_model, backbone_size, head_type):
    train_cfg = cfg.get("train_cfg")
    test_cfg = cfg.get("test_cfg")
    depther = build_depther(cfg.model, train_cfg=train_cfg, test_cfg=test_cfg)

    depther.backbone.forward = partial(
        backbone_model.get_intermediate_layers,
        n=cfg.model.backbone.out_indices,
        reshape=True,
        return_class_token=cfg.model.backbone.output_cls_token,
        norm=cfg.model.backbone.final_norm,
    )

    if hasattr(backbone_model, "patch_size"):
        depther.backbone.register_forward_pre_hook(lambda _, x: CenterPadding(backbone_model.patch_size)(x[0]))

    return depther


BACKBONE_SIZE = "large" # in ("small", "base", "large" or "giant")


backbone_archs = {
    "small": "vits14",
    "base": "vitb14",
    "large": "vitl14",
    "giant": "vitg14",
}
backbone_arch = backbone_archs[BACKBONE_SIZE]
backbone_name = f"dinov2_{backbone_arch}"

backbone_model = torch.hub.load(repo_or_dir="/root/.cache/torch/hub/facebookresearch_dinov2_main", model=backbone_name, source='local')
# backbone_model = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model=backbone_name)
backbone_model.eval()
backbone_model.cuda()



def load_config_from_url(url: str) -> str:
    with urllib.request.urlopen(url) as f:
        return f.read().decode()


HEAD_DATASET = "nyu" # in ("nyu", "kitti")
HEAD_TYPE = "dpt" # in ("linear", "linear4", "dpt")



DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"
head_config_url = f"{DINOV2_BASE_URL}/{backbone_name}/{backbone_name}_{HEAD_DATASET}_{HEAD_TYPE}_config.py"
head_checkpoint_url = f"{DINOV2_BASE_URL}/{backbone_name}/{backbone_name}_{HEAD_DATASET}_{HEAD_TYPE}_head.pth"


cfg_str = load_config_from_url(head_config_url)
cfg = mmengine.Config.fromstring(cfg_str, file_format=".py")


model = create_depther(
    cfg,
    backbone_model=backbone_model,
    backbone_size=BACKBONE_SIZE,
    head_type=HEAD_TYPE,
)

load_checkpoint(model, head_checkpoint_url, map_location="cpu")
model.eval()
model.cuda()

# for name in model.state_dict():
#     print(name)


# ========== 配置区域 ==========
DATASET = "Real"           # "Real" or "CAMERA"
MODE = "test"              # "train" or "test"
DEPTH_SUFFIX = "_dinov2_large_new_depth"  # 深度文件后缀，完整文件名为: {number}{DEPTH_SUFFIX}.npy
# ==============================

# Get base directory (parent of tools/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 根据模式选择列表文件和数据目录
if MODE == "train":
    list_path = os.path.join(BASE_DIR, 'data', DATASET, 'train_list_all.txt')
    data_subdir = 'train'
elif MODE == "test":
    list_path = os.path.join(BASE_DIR, 'data', DATASET, 'test_list_all.txt')
    data_subdir = 'test'
else:
    raise ValueError(f"Invalid MODE: {MODE}. Must be 'train' or 'test'")

img_list = [line.rstrip('\n') for line in open(list_path)]

print(f"Dataset: {DATASET}, Mode: {MODE}")
print(f"Depth suffix: {DEPTH_SUFFIX}.npy")
print(f"Found {len(img_list)} images to process\n")

for idx, img in enumerate(img_list):
    # img format: train/scene_X/0000 or test/scene_X/0000
    # Real file path: data/Real/train/scene_X/0000_color.png or data/Real/test/scene_X/0000_color.png
    parts = img.split('/')  # ['train'/'test', 'scene_X', '0000']
    scene = parts[1]  # scene_X
    number = parts[2]  # 0000
    
    img_path = os.path.join(BASE_DIR, 'data', DATASET, data_subdir, scene, number + '_color.png')
    depth_save_path = os.path.join(BASE_DIR, 'data', DATASET, data_subdir, scene, number + DEPTH_SUFFIX + '.npy')
    
    # Skip if already processed
    if os.path.exists(depth_save_path):
        print(f"[{idx+1}/{len(img_list)}] Skip (already exists): {scene}/{number}")
        continue
    
    if not os.path.exists(img_path):
        print(f"[{idx+1}/{len(img_list)}] Error: File not found: {img_path}")
        continue
    
    print(f"[{idx+1}/{len(img_list)}] Processing: {scene}/{number}")
    image = Image.open(img_path).convert('RGB') 

    def make_depth_transform() -> transforms.Compose:
        return transforms.Compose([
            transforms.ToTensor(),
            lambda x: 255.0 * x[:3], # Discard alpha component and scale by 255
            transforms.Normalize(
                mean=(123.675, 116.28, 103.53),
                std=(58.395, 57.12, 57.375),
            ),
        ])



    transform = make_depth_transform()

    scale_factor = 1
    rescaled_image = image.resize((scale_factor * image.width, scale_factor * image.height))
    transformed_image = transform(rescaled_image)
    batch = transformed_image.unsqueeze(0).cuda()# Make a batch of one image

    with torch.inference_mode():
        # start = time.time()
        result = model.whole_inference(batch, img_meta=None, rescale=True)
        # end = time.time()
        # print(end-start)

    # Save depth as .npy file
    np.save(depth_save_path, result.cpu().numpy())
    print(f"  ✓ Saved: {number}{DEPTH_SUFFIX}.npy")

print(f"\n✅ Depth generation completed!")

