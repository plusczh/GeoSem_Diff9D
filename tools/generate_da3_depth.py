#!/usr/bin/env python3
"""
Generate metric depth npy files with Depth Anything 3 (DA3METRIC-LARGE).

This script uses the DA3METRIC-LARGE model for monocular metric depth estimation.
It supports both CAMERA and Real datasets in train or test mode.

Usage:
    1. Modify the configuration section below
    2. Run: python tools/generate_da3_depth.py

Reference:
    - Depth Anything 3: https://github.com/ByteDance-Seed/Depth-Anything-3
    - DA3METRIC-LARGE: 0.35B parameters, Apache 2.0 license
    - Metric depth formula: metric_depth = focal * net_output / 300.0
"""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download

# Add DA3 source path
REPO_ROOT = Path(__file__).resolve().parents[1]
DA3_SRC = REPO_ROOT / "third_party" / "Depth-Anything-3-main" / "src"
sys.path.insert(0, str(DA3_SRC))

from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY


# ========== 配置区域 ==========
DATASET = "CAMERA"                    # "Real" or "CAMERA"
MODE = "train"                       # "train" or "test"
DEPTH_SUFFIX = "_da3_metric_depth"  # 深度文件后缀，完整文件名为: {number}{DEPTH_SUFFIX}.npy
MODEL_NAME = "da3metric-large"      # 本地模型配置名称
HF_REPO_ID = "depth-anything/DA3METRIC-LARGE"  # HuggingFace模型仓库
PROCESS_RES = 504                   # 处理分辨率
SKIP_EXISTING = True                # 是否跳过已存在的文件

# 权重文件路径 (如果为None则从HuggingFace下载，否则使用本地路径)
# 可以手动下载后设置：LOCAL_WEIGHTS_PATH = "/path/to/model.safetensors"
LOCAL_WEIGHTS_PATH = "/mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D/weights/model.safetensors"

# HuggingFace镜像 (解决网络问题，设置为None则使用默认)
# 例如: HF_MIRROR = "https://hf-mirror.com"
HF_MIRROR = "https://hf-mirror.com"
# ==============================

# DA3 度量深度公式: metric_depth = focal * net_output / 300.0
METRIC_SCALE = 300.0

# 数据集对应的焦距 (fx)
FOCAL_LENGTHS = {
    "Real": 591.0125,    # Real275 dataset
    "CAMERA": 577.5,  # CAMERA dataset (synthetic)
}

# ImageNet normalization
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_da3_model(model_name: str, hf_repo_id: str, device: torch.device, 
                   local_weights_path: str = None, hf_mirror: str = None):
    """
    Load DA3 model using local config and HuggingFace weights.
    
    Args:
        model_name: Local model config name (e.g., 'da3metric-large')
        hf_repo_id: HuggingFace repository ID
        device: Device for inference
        local_weights_path: Optional local path to weights file
        hf_mirror: Optional HuggingFace mirror URL
        
    Returns:
        Loaded DA3 model
    """
    print(f"Loading DA3 model config: {model_name}")
    
    # Load config and create model
    config_path = MODEL_REGISTRY[model_name]
    config = load_config(config_path)
    model = create_object(config)
    
    # Load weights
    if local_weights_path and os.path.exists(local_weights_path):
        # Use local weights
        print(f"Loading weights from local path: {local_weights_path}")
        weights_path = local_weights_path
    else:
        # Download from HuggingFace
        if hf_mirror:
            os.environ["HF_ENDPOINT"] = hf_mirror
            print(f"Using HuggingFace mirror: {hf_mirror}")
        
        print(f"Downloading weights from HuggingFace: {hf_repo_id}")
        try:
            weights_path = hf_hub_download(repo_id=hf_repo_id, filename="model.safetensors")
        except Exception as e:
            print(f"Failed to download, trying pytorch format: {e}")
            weights_path = hf_hub_download(repo_id=hf_repo_id, filename="pytorch_model.bin")
    
    # Load state dict
    print(f"Loading weights from: {weights_path}")
    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location="cpu")
    
    # Remove 'model.' prefix from keys if present
    if any(k.startswith("model.") for k in state_dict.keys()):
        print("Removing 'model.' prefix from state dict keys...")
        state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
    
    # Load state dict
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"Warning: {len(missing_keys)} missing keys in state dict")
    if unexpected_keys:
        print(f"Warning: {len(unexpected_keys)} unexpected keys in state dict")
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully on {device}")
    return model


def preprocess_image(image: Image.Image, process_res: int = 504) -> tuple:
    """
    Preprocess image for DA3 model.
    
    Args:
        image: PIL Image
        process_res: Target resolution
        
    Returns:
        Preprocessed tensor and original size
    """
    original_size = image.size  # (W, H)
    
    # Resize to process resolution (maintaining aspect ratio)
    w, h = original_size
    scale = process_res / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Make dimensions divisible by 14 (patch size)
    new_w = (new_w // 14) * 14
    new_h = (new_h // 14) * 14
    
    image_resized = image.resize((new_w, new_h), Image.BILINEAR)
    
    # Convert to tensor and normalize
    img_tensor = torch.from_numpy(np.array(image_resized)).float()
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0) / 255.0  # (1, 3, H, W)
    
    # ImageNet normalization
    img_tensor = (img_tensor - IMAGENET_MEAN) / IMAGENET_STD
    
    return img_tensor, original_size, (new_w, new_h)


def process_single_image(
    model,
    image_path: str,
    focal_length: float,
    process_res: int,
    device: torch.device,
) -> np.ndarray:
    """
    Process a single image and return metric depth.
    
    Args:
        model: DA3 model
        image_path: Path to input image
        focal_length: Camera focal length in pixels
        process_res: Processing resolution
        device: Device for inference
        
    Returns:
        Metric depth array with shape [1, 1, H, W]
    """
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    img_tensor, original_size, processed_size = preprocess_image(image, process_res)
    img_tensor = img_tensor.to(device)
    
    # Add batch dimension for multi-view format (B, N, C, H, W)
    img_tensor = img_tensor.unsqueeze(0)  # (1, 1, 3, H, W)
    
    # Run inference
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            output = model(img_tensor)
    
    # Get depth prediction
    depth = output["depth"].squeeze()  # (H, W)
    depth = depth.float().cpu().numpy()
    
    # Resize to original image size
    if depth.shape[0] != original_size[1] or depth.shape[1] != original_size[0]:
        depth = cv2.resize(
            depth,
            (original_size[0], original_size[1]),  # (W, H)
            interpolation=cv2.INTER_LINEAR,
        )
    
    # Convert to metric depth: metric_depth = focal * net_output / 300.0
    metric_depth = focal_length * depth / METRIC_SCALE
    
    # Reshape to [1, 1, H, W] to match existing format
    metric_depth = metric_depth[np.newaxis, np.newaxis, :, :]
    
    return metric_depth


# ========== Main Script ==========

# Get base directory and paths
BASE_DIR = REPO_ROOT
data_root = BASE_DIR / "data" / DATASET

# 根据模式选择列表文件
if MODE == "train":
    list_path = data_root / "train_list_all.txt"
elif MODE == "test":
    list_path = data_root / "test_list_all.txt"
else:
    raise ValueError(f"Invalid MODE: {MODE}. Must be 'train' or 'test'")

# Get focal length for dataset
focal_length = FOCAL_LENGTHS.get(DATASET, 591.0125)

# Print configuration
print("=" * 60)
print("Depth Anything 3 - Metric Depth Generation")
print("=" * 60)
print(f"Dataset: {DATASET}")
print(f"Mode: {MODE}")
print(f"Model: {MODEL_NAME} (HF: {HF_REPO_ID})")
print(f"Focal length: {focal_length}")
print(f"Depth suffix: {DEPTH_SUFFIX}.npy")
print(f"Process resolution: {PROCESS_RES}")
print(f"Skip existing: {SKIP_EXISTING}")
print("=" * 60)

# Check list file exists
if not list_path.exists():
    print(f"Error: List file not found: {list_path}")
    sys.exit(1)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_da3_model(MODEL_NAME, HF_REPO_ID, device, LOCAL_WEIGHTS_PATH, HF_MIRROR)

# Read image list
img_list = [line.rstrip('\n') for line in open(list_path)]
print(f"Found {len(img_list)} images to process\n")

# Process each image
success_count = 0
skip_count = 0
error_count = 0

for idx, img in enumerate(img_list):
    # img format: train/scene_X/0000 or test/scene_X/0000
    parts = img.split('/')
    if len(parts) < 3:
        print(f"[{idx+1}/{len(img_list)}] Invalid path format: {img}")
        error_count += 1
        continue
    
    scene = parts[1]   # scene_X
    number = parts[2]  # 0000
    
    # Construct file paths
    img_path = data_root / MODE / scene / f"{number}_color.png"
    depth_save_path = data_root / MODE / scene / f"{number}{DEPTH_SUFFIX}.npy"
    
    # # Skip if already processed
    # if SKIP_EXISTING and depth_save_path.exists():
    #     print(f"[{idx+1}/{len(img_list)}] Skip (already exists): {scene}/{number}")
    #     skip_count += 1
    #     continue
    
    # Check if input image exists
    if not img_path.exists():
        print(f"[{idx+1}/{len(img_list)}] Error: File not found: {img_path}")
        error_count += 1
        continue
    
    print(f"[{idx+1}/{len(img_list)}] Processing: {scene}/{number}")
    
    try:
        # Process image
        metric_depth = process_single_image(
            model,
            str(img_path),
            focal_length,
            PROCESS_RES,
            device,
        )
        
        # Save depth as .npy file
        np.save(str(depth_save_path), metric_depth)
        print(f"  ✓ Saved: {number}{DEPTH_SUFFIX}.npy")
        success_count += 1
        
    except Exception as e:
        print(f"  ✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        error_count += 1
        continue

# Print summary
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print(f"Total images: {len(img_list)}")
print(f"Successfully processed: {success_count}")
print(f"Skipped (already exists): {skip_count}")
print(f"Errors: {error_count}")
print("=" * 60)
print("\n✅ DA3 metric depth generation completed!")
