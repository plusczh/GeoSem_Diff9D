#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate metric depth npy files with Metric3D v2."
    )
    repo_root = Path(__file__).resolve().parents[1]
    default_real_root = repo_root / "data" / "Real"
    default_list = default_real_root / "train_list_all.txt"

    parser.add_argument(
        "--list-file",
        type=Path,
        default=default_list,
        help="Path to a txt file containing relative image prefixes (e.g. train/scene_1/0000).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_real_root,
        help="Root directory that contains the Real dataset folders.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="metric3d_vit_large",
        choices=list(MODEL_SPECS.keys()),
        help="Metric3D hub model name.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device used for inference."
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_metric3d_depth.npy",
        help="Suffix for the generated depth files.",
    )
    parser.add_argument(
        "--fx",
        type=float,
        default=591.0125,
        help="Camera focal length (fx) for converting canonical depth to metric scale.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip frames that already contain the target depth npy.",
    )
    return parser.parse_args()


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
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    metric3d_repo = repo_root / "third_party" / "Metric3D"
    device = torch.device(args.device)

    if args.model not in MODEL_SPECS:
        raise ValueError(f"Unsupported model {args.model}")
    input_size = MODEL_SPECS[args.model]

    model = load_metric3d_model(metric3d_repo, args.model, device)

    with open(args.list_file, "r") as f:
        img_list = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(img_list)} entries from {args.list_file}")

    for idx, rel_path in enumerate(img_list):
        base_path = args.data_root / rel_path
        color_path = base_path.with_name(base_path.name + "_color.png")
        save_path = base_path.with_name(base_path.name + args.suffix)

        if args.skip_existing and save_path.exists():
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
        depth = depth * (args.fx / CANONICAL_FOCAL)
        depth_np = depth.cpu().numpy()[None, None, :, :]

        np.save(str(save_path), depth_np)
        try:
            rel_path = save_path.relative_to(repo_root)
        except ValueError:
            rel_path = save_path
        print(f"[{idx+1}/{len(img_list)}] Saved metric depth to {rel_path}")

    print("Metric3D depth generation completed.")


if __name__ == "__main__":
    main()

