## GeoSem-Diff9D: 基于几何语义扩散的开放词汇单目 9D 位姿估计

PyTorch implementation of **Open-Vocabulary Monocular 9D Pose Estimation via Geometric-Semantic Diffusion** (GeoSem-Diff9D).

本仓库是 GeoSem-Diff9D 的 PyTorch 实现，基于 [MonoDiff9D](https://arxiv.org/abs/2504.10433)（ICRA'25，J. Liu 等，[Diff9D](https://github.com/CNJianLiu/Diff9D) 的单目扩展版本）扩展而来。相比原方法，主要改动：

- 深度先验由 DINOv2 相对深度改为 **Depth Anything V3 度量深度**
- 视觉编码器由 ResNet18 改为 **DINOv3 ViT-L/16**
- 引入 **CLIP 文本特征** 作为语义锚点，通过交叉注意力注入视觉与几何双分支
- 支持 Leave-One-Out 开放词汇实验与暗光 / 遮挡鲁棒性测试

<p align="center">
<img src="image/Fig0.png" alt="intro" width="100%"/>
</p>

下面按 **环境 → 权重 → 数据 → 预处理 → 训练 → 测试** 的顺序说明复现步骤。原版 MonoDiff9D 的基线复现同样适用，只需使用对应的配置文件。

---

## 1. 环境安装

已在以下环境训练和测试：
- Ubuntu 20.04
- Python 3.8.15
- PyTorch 1.12.0
- CUDA 11.3

```bash
conda env create -f environment.yaml
conda activate DIFF6D

# 文本条件（CLIP）
pip install open_clip_torch

# Depth Anything V3 深度生成
pip install safetensors huggingface_hub
```

完整依赖也可参考 `requirements_monodiff9d.txt`。

---

## 2. 预训练权重

| 权重 | 放置路径 | 来源 |
|---|---|---|
| DINOv3 ViT-L/16 | `checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | [Meta DINOv3](https://github.com/facebookresearch/dinov3) |
| Depth Anything 3 (DA3METRIC-LARGE) | `weights/model.safetensors` | [HF depth-anything/DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) |
| CLIP ViT-H-14 (laion2b_s32b_b79k) | 修改各配置文件 `text_condition.local_pretrained_path` 指向本地 `open_clip_pytorch_model.bin` | [HF laion/CLIP-ViT-H-14-laion2B-s32B-b79K](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) |
| MonoDiff9D 基线 `epoch_300.pth`（可选，仅用于原版评估） | `log1/rgb_diffusion_pose/` | [Google Drive](https://drive.google.com/file/d/1ZDk0nqsekIXFcUOVdxxnP8AbKF8zZWip/view?usp=sharing) |

`third_party/` 目录未纳入版本管理，需要手动获取以下代码：

| 目录 | 来源 |
|---|---|
| `third_party/dinov3-main` | https://github.com/facebookresearch/dinov3 |
| `third_party/Depth-Anything-3-main` | https://github.com/ByteDance-Seed/Depth-Anything-3 |
| `third_party/Metric3D` | https://github.com/YvanYin/Metric3D（可选，仅使用 Metric3D 深度时需要） |

另外，`tools/depth_recovery.py` 中 DINOv2 的 `torch.hub.load` 本地路径为硬编码，使用 DINOv2 深度时需按本机情况修改。

---

## 3. 数据集

下载 [NOCS](https://github.com/hughw19/NOCS_CVPR2019) 数据集（[camera_train](http://download.cs.stanford.edu/orion/nocs/camera_train.zip)、[camera_test](http://download.cs.stanford.edu/orion/nocs/camera_val25K.zip)、[camera_composed_depths](http://download.cs.stanford.edu/orion/nocs/camera_composed_depth.zip)、[real_train](http://download.cs.stanford.edu/orion/nocs/real_train.zip)、[real_test](http://download.cs.stanford.edu/orion/nocs/real_test.zip)、[ground truths](http://download.cs.stanford.edu/orion/nocs/gts.zip)、[mesh models](http://download.cs.stanford.edu/orion/nocs/obj_models.zip)、[segmentation results](https://drive.google.com/file/d/1hNmNRr7YRCgg-c_qdvaIzKEd2g4Kac3w/view?usp=sharing)）和 [Wild6D](https://ucsdcloud-my.sharepoint.com/:u:/r/personal/yafu_ucsd_edu/Documents/Wild6D/test_set.zip)（可选）。数据处理可参考 [IST-Net](https://github.com/CVMI-Lab/IST-Net)。

解压后放在**仓库根目录的 `data/` 下**（`train.py` / `test.py` 均从 `BASE_DIR/data` 读取）：

```
MonoDiff9D/
├── data/
│   ├── CAMERA/                 # camera_train 解压
│   ├── camera_full_depths/     # camera_composed_depth 解压
│   ├── Real/                   # real_train + real_test 解压
│   ├── gts/                    # ground truths
│   ├── obj_models/             # mesh models
│   ├── segmentation_results/   # Mask-RCNN 分割结果
│   └── Wild6D/                 # 可选
├── config/
├── train.py
└── ...
```

原作者提供的预处理版 [real_test](https://drive.google.com/drive/folders/1Vt2ejrx-qymPv0KOENEDdnOkXabmyF_U?usp=sharing) 可直接用于原版 MonoDiff9D 的评估。

---

## 4. 数据预处理（必做）

### 4.1 生成标注与数据列表

```bash
python data_processing.py
```

- 生成 `data/*/train_list_all.txt`、`test_list_all.txt`，以及每帧的 `_label.pkl`（含 class / pose / scale）。
- **默认只处理 CAMERA 训练集**（`annotate_camera_train`）。需要使用 Real 数据训练或测试时，请打开脚本末尾 `__main__` 部分，取消 `annotate_real_train(data_dir)` 和 `annotate_test_data(data_dir)` 的注释后再运行。

### 4.2 生成深度文件

根据配置文件中 `train_dataset.depth_type` / `test.depth_type` 的取值生成对应深度：

**DINOv2 相对深度**（`depth_type: dinov2`，基线配置使用）

```bash
python tools/depth_recovery.py
```

生成 `*_dinov2_depth.npy`，与图像同目录存放。

**Depth Anything V3 度量深度**（`depth_type: da3`，GeoSem-Diff9D 各配置使用）

```bash
python tools/generate_da3_depth.py
```

- 生成 `*_da3_metric_depth.npy`。
- 脚本顶部 `DATASET`（`CAMERA` / `Real`）和 `MODE`（`train` / `test`）为硬编码，需修改后**分别运行 4 次**以覆盖 CAMERA-train / CAMERA-test / Real-train / Real-test。
- `CUDA_VISIBLE_DEVICES` 和 `LOCAL_WEIGHTS_PATH` 同样为硬编码，按本机环境修改。
- 运行时请确认日志输出 `Missing keys: 0, Unexpected keys: 0`，否则权重未正确加载，深度值无效。详见 `tools/DA3_DEPTH_FIX_SUMMARY.md`。

---

## 5. 配置文件说明

| 配置文件 | 深度 | 视觉编码器 | CLIP 文本 | 说明 |
|---|---|---|---|---|
| `config/rgb_diffusion_pose.yaml` | dinov2 | resnet18 | 关 | MonoDiff9D 基线 |
| `config/rgb_diffusion_pose_fixed_pretrained_dinov3.yaml` | dinov2 | dinov3 | 关 | DINOv3 预训练阶段，作为后续配置的微调起点 |
| `config/dinov3_pretrained_da3_all.yaml` | da3 | dinov3 | 关 | + DA3 度量深度 |
| `config/dinov3_pretrained_da3_clip_all.yaml` | da3 | dinov3 | 开（cross_attention） | + CLIP 语义锚点 |
| `config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml` | da3 | dinov3 | 开（cross_attention） | 完整方案 |

`config/dinov3_pretrained_*` 系列配置的 `pretrain.checkpoint_path` 指向 `log1/rgb_diffusion_pose_fixed_pretrained_dinov3/best_model.pth`，需先完成该阶段训练，或将已有权重放到该路径。

---

## 6. 训练

```bash
# 单 GPU
python train.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml

# 多 GPU
python train.py --gpus 0,1,2,3 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml

# 从 checkpoint 续训
python train.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --checkpoint_epoch 100
```

- 日志：`log1/<配置名>/training_logger.log`，TensorBoard 事件同目录
- 权重：`log1/<配置名>/epoch_*.pth`，以及按验证集 `10°, 10cm` 选出的 `best_model.pth`
- 验证周期由配置中 `per_val` 控制

---

## 7. 测试

```bash
# 加载 best_model.pth
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1

# 加载指定 epoch
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch 200

# 使用 GT mask
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1 --mask_label

# 仅评估已有结果（跳过推理）
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1 --only_eval
```

- 推理结果：`log1/<配置名>/eval_epoch-1/results_*.pkl`
- 评估指标：`log1/<配置名>/test_epoch-1_logger.log`（含 IoU25/50/75、5°/10° 与 2cm/5cm/10cm 组合精度、逐类别结果）

原版 MonoDiff9D 基线评估：

```bash
python test.py --gpus 0 --config config/rgb_diffusion_pose.yaml --test_epoch 300
```

---

## 8. 鲁棒性测试（暗光 / 遮挡）

在测试阶段对图像施加暗光或遮挡扰动：

```bash
# 暗光（亮度 0.3）
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1 --visual_constraint low_light_moderate

# 遮挡（20% 区域）
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1 --visual_constraint occlusion_moderate --occlusion_ratio 0.2
```

- 预设场景：`low_light_mild / moderate / severe`、`occlusion_mild / moderate / severe`、`combined_moderate / severe`、`normal`
- 自定义参数：`--low_light_brightness`、`--low_light_gamma`、`--occlusion_ratio`、`--occlusion_num`
- 结果目录带场景后缀：`log1/<配置名>/eval_epoch-1_low_light_moderate/`
- 详细说明见 [docs/VISUAL_CONSTRAINT_GUIDE.md](docs/VISUAL_CONSTRAINT_GUIDE.md)

---

## 9. Leave-One-Out 开放词汇实验

6 个类别各对应一份配置（`leave_one_out.enable: True`，`held_out_category` 为对应类别）：

```
config/dinov3_pretrained_da3_clip_nocsLoss_{bottle,bowl,camera,can,laptop,mug}.yaml
```

训练 / 测试命令与第 6、7 节相同，测试时仅评估留出类别。详细说明与批量脚本见 [docs/LEAVE_ONE_OUT_GUIDE.md](docs/LEAVE_ONE_OUT_GUIDE.md)。

---

## 10. 结果汇总

```bash
python extract_metrics_fixed.py
```

扫描 `log1/*/training_logger.log`，提取每次验证的整体指标与逐类别指标，生成 `model_metrics_summary.xlsx`。脚本内 `log_dir` 为硬编码路径，按需修改。

---

## 常见问题

**Q: CUDA out of memory**
减小配置文件 `train_dataloader` 中的 `syn_bs` / `real_bs`。

**Q: 找不到 `*_label.pkl` 或 `*_list.txt`**
未执行第 4.1 节的 `data_processing.py`，或 Real 数据的标注函数未取消注释。

**Q: 找不到 `*_da3_metric_depth.npy` / `*_dinov2_depth.npy`**
未执行第 4.2 节，或 DA3 脚本的 `DATASET` / `MODE` 没有覆盖到当前使用的数据子集。

**Q: CLIP / DINOv2 权重加载失败**
相关路径在配置文件或脚本中为硬编码绝对路径，请按本机实际情况修改。

---

## Citation
If you find our work useful, please consider citing:
```latex
@Article{GeoSemDiff9D,
  title  = {基于几何语义扩散的开放词汇单目9D位姿估计},
  author = {王恩达, 王恩旺},
  journal= {计算机系统应用},
  year   = {2026}
}
```
本工作基于 MonoDiff9D，原论文引用如下：
```latex
@InProceedings{MonoDiff9D,
  title={MonoDiff9D: Monocular Category-Level 9D Object Pose Estimation via Diffusion Model},
  author={Liu, Jian and Sun, Wei and Yang, Hui and Zheng, Jin and Geng, Zichen and Rahmani, Hossein and Mian, Ajmal},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year={2025}
}
```

## Acknowledgment
Our implementation leverages the code from [Diff9D](https://github.com/CNJianLiu/Diff9D), [DPDN](https://github.com/JiehongLin/Self-DPDN), and [IST-Net](https://github.com/CVMI-Lab/IST-Net).

## Licence

This project is licensed under the terms of the MIT license.
