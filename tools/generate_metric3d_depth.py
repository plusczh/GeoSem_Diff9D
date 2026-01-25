#!/usr/bin/env python3
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# ==================== 配置参数 ====================
REPO_ROOT = Path(__file__).resolve().parents[1]

# 数据集: "Real" 或 "CAMERA"
DATASET = "CAMERA"

# 模式: "train" 或 "test"
MODE = "train"

# 模型名称，可选: metric3d_vit_small, metric3d_vit_large, metric3d_vit_giant2,
#               metric3d_convnext_tiny, metric3d_convnext_large
MODEL_NAME = "metric3d_vit_large"

# 推理设备
DEVICE = "cuda"

# 生成的深度文件后缀
SUFFIX = "_metric3d_depth.npy"

# 相机焦距 (fx)，用于将 canonical depth 转换为 metric scale
FX = 591.0125

# 是否跳过已存在的深度文件
SKIP_EXISTING = True
# =================================================

# 根据 DATASET 和 MODE 自动生成路径
DATA_ROOT = REPO_ROOT / "data" / DATASET
if MODE == "train":
    LIST_FILE = DATA_ROOT / "train_list_all.txt"
elif MODE == "test":
    LIST_FILE = DATA_ROOT / "test_list_all.txt"
else:
    raise ValueError(f"Invalid MODE: {MODE}. Must be 'train' or 'test'")


MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
CANONICAL_FOCAL = 1000.0

MODEL_SPECS = {
    "metric3d_vit_small": (616, 1064),
    "metric3d_vit_large": (616, 1064),
    "metric3d_vit_giant2": (616, 1064),
    "metric3d_convnext_tiny": (544, 1216),
    "metric3d_convnext_large": (544, 1216),
}


def prepare_image(image, input_size):
    h, w = image.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    resized = cv2.resize(
        image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR
    )
    pad_h = input_size[0] - resized.shape[0]
    pad_w = input_size[1] - resized.shape[1]
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=MEAN.tolist(),
    )
    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).float()
    tensor = (tensor - torch.from_numpy(MEAN)[:, None, None]) / torch.from_numpy(STD)[
        :, None, None
    ]
    return tensor.unsqueeze(0), (pad_top, pad_bottom, pad_left, pad_right), (h, w)


def remove_padding_and_resize(depth, pads, original_hw):
    pad_top, pad_bottom, pad_left, pad_right = pads
    h_end = depth.shape[-2] - pad_bottom if pad_bottom > 0 else depth.shape[-2]
    w_end = depth.shape[-1] - pad_right if pad_right > 0 else depth.shape[-1]
    depth = depth[..., pad_top:h_end, pad_left:w_end]
    depth = F.interpolate(
        depth, size=original_hw, mode="bilinear", align_corners=False
    )
    return depth


def load_metric3d_model(repo_path, model_name, device):
    sys.path.insert(0, str(repo_path))
    model = torch.hub.load(
        str(repo_path), model_name, pretrain=True, source="local"
    )
    return model.to(device).eval()


def main():
    metric3d_repo = REPO_ROOT / "third_party" / "Metric3D"
    device = torch.device(DEVICE)

    if MODEL_NAME not in MODEL_SPECS:
        raise ValueError(f"Unsupported model {MODEL_NAME}")
    input_size = MODEL_SPECS[MODEL_NAME]

    model = load_metric3d_model(metric3d_repo, MODEL_NAME, device)

    with open(LIST_FILE, "r") as f:
        img_list = [line.strip() for line in f if line.strip()]

    print(f"Dataset: {DATASET}, Mode: {MODE}")
    print(f"Depth suffix: {SUFFIX}")
    print(f"Found {len(img_list)} images to process\n")

    for idx, rel_path in enumerate(img_list):
        base_path = DATA_ROOT / rel_path
        color_path = base_path.with_name(base_path.name + "_color.png")
        save_path = base_path.with_name(base_path.name + SUFFIX)

        if SKIP_EXISTING and save_path.exists():
            print(f"[{idx+1}/{len(img_list)}] Skip existing {rel_path}")
            continue

        if not color_path.exists():
            print(f"[{idx+1}/{len(img_list)}] Missing image: {color_path}")
            continue

        image = cv2.imread(str(color_path))[:, :, ::-1]
        if image is None:
            print(f"[{idx+1}/{len(img_list)}] Failed to load {color_path}")
            continue

        tensor, pads, original_hw = prepare_image(image, input_size)
        tensor = tensor.to(device)

        with torch.no_grad():
            pred_depth, _, _ = model.inference({"input": tensor})

        depth = remove_padding_and_resize(
            pred_depth, pads, original_hw
        ).squeeze(0)
        depth = depth * (FX / CANONICAL_FOCAL)
        depth_np = depth.cpu().numpy()[None, None, :, :]

        np.save(str(save_path), depth_np)
        try:
            display_path = save_path.relative_to(REPO_ROOT)
        except ValueError:
            display_path = save_path
        print(f"[{idx+1}/{len(img_list)}] Saved metric depth to {display_path}")

    print(f"\n✅ Metric3D depth generation completed for {DATASET}/{MODE}!")


if __name__ == "__main__":
    main()

