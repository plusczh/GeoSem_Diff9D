# MonoDiff9D 使用指南

本指南详细介绍如何下载数据、安装环境、评估预训练模型以及训练自己的模型。

---

## 目录

1. [环境安装](#1-环境安装)
2. [数据集下载与准备](#2-数据集下载与准备)
3. [预训练模型评估](#3-预训练模型评估)
4. [模型训练](#4-模型训练)
5. [常见问题](#5-常见问题)

### 进阶文档

- [Leave-One-Out 开放词汇实验指南](docs/LEAVE_ONE_OUT_GUIDE.md) - 在 REAL275 上验证零样本泛化能力

---

## 1. 环境安装

### 系统要求
- Ubuntu 20.04
- Python 3.8.15
- PyTorch 1.12.0
- CUDA 11.3

### 安装步骤

**方法一：使用 Conda 环境文件安装（推荐）**

```bash
# 创建并激活 conda 环境
conda env create -f environment.yaml
conda activate DIFF6D
```

**方法二：手动安装**

```bash
# 1. 创建 conda 环境
conda create -n monodiff9d python=3.8.15
conda activate monodiff9d

# 2. 安装 PyTorch (CUDA 11.3)
pip install torch==1.12.0+cu113 torchvision==0.13.0+cu113 torchaudio==0.12.0+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# 3. 安装其他依赖
pip install gorilla-core==0.2.5.3
pip install open3d==0.17.0
pip install opencv-python==4.8.1.78
pip install timm==0.9.10
pip install einops==0.7.0
pip install diffusers==0.23.1
pip install tensorboardx==2.6.2.2
pip install scipy scikit-learn matplotlib pandas
pip install pyquaternion pyyaml tqdm tabulate termcolor
```

---

## 2. 数据集下载与准备

### 2.1 下载 NOCS 数据集

从以下链接下载所有必需文件：

| 数据文件 | 下载链接 |
|---------|---------|
| camera_train | http://download.cs.stanford.edu/orion/nocs/camera_train.zip |
| camera_test | http://download.cs.stanford.edu/orion/nocs/camera_val25K.zip |
| camera_composed_depths | http://download.cs.stanford.edu/orion/nocs/camera_composed_depth.zip |
| real_train | http://download.cs.stanford.edu/orion/nocs/real_train.zip |
| real_test | http://download.cs.stanford.edu/orion/nocs/real_test.zip |
| ground truths | http://download.cs.stanford.edu/orion/nocs/gts.zip |
| mesh models | http://download.cs.stanford.edu/orion/nocs/obj_models.zip |
| segmentation results | [Google Drive](https://drive.google.com/file/d/1hNmNRr7YRCgg-c_qdvaIzKEd2g4Kac3w/view?usp=sharing) |

### 2.2 下载 Wild6D 数据集（可选）

| 数据文件 | 下载链接 |
|---------|---------|
| Wild6D testset | [OneDrive](https://ucsdcloud-my.sharepoint.com/:u:/r/personal/yafu_ucsd_edu/Documents/Wild6D/test_set.zip) |

### 2.3 整理数据目录结构

将下载的数据解压并按照以下结构组织在项目根目录的 `data` 文件夹中：

```
MonoDiff9D/
├── data/
│   ├── CAMERA/           # camera_train 解压后
│   ├── camera_full_depths/   # camera_composed_depths 解压后
│   ├── Real/             # real_train 和 real_test 解压后
│   ├── gts/              # ground truths 解压后
│   ├── obj_models/       # mesh models 解压后
│   ├── segmentation_results/  # 分割结果解压后
│   └── Wild6D/           # Wild6D 数据集（可选）
├── config/
├── model/
├── ...
```

### 2.4 生成标注与数据列表（必选）

下载完 NOCS 数据后，需要先运行 `data_processing.py` 以创建 `*_list.txt` 及 `_label.pkl`，这些文件会在训练/评估时被 `provider/TrainingDataset` 直接读取。

```bash
cd /mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D
python data_processing.py
```

- 默认会遍历 `data/Real`（可自行取消脚本末尾的注释以处理 CAMERA）。
- 输出包括 `data/Real/{train,test}_list_all.txt`、`*_list.txt` 以及每帧的 `*_label.pkl`（包含 class/pose/scale）。
- 若你已自行生成这些文件，可跳过此步，但需确保路径与脚本保持一致。

### 2.5 生成深度图（必选，任选其中一种）

MonoDiff9D 支持两种深度先验：

1. **DINOv2 相对深度**（默认）  
   使用下列脚本批量生成 `*_dinov2_depth.npy`：

```bash
cd /mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D
python tools/depth_recovery.py
```

- 脚本默认读取 `data/Real/train_list_all.txt`，可根据需要修改 `train_list_path`。
- 需要先安装 `dinov2`、`mmengine` 等依赖，并确保 GPU/显存充足（DINOv2-L 默认占用较大）。
- 若目录中已存在对应的 `.npy`，脚本会自动跳过。

2. **Metric3D v2 度量深度（可选新方案）**  
   若希望直接获得绝对尺度的深度，可运行新增脚本生成 `*_metric3d_depth.npy`：

```bash
cd /mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D
python tools/generate_metric3d_depth.py \
  --list-file data/Real/train_list_all.txt \
  --data-root data/Real \
  --model metric3d_vit_large \
  --suffix _metric3d_depth.npy
```

- 依赖 `third_party/Metric3D`，默认使用 PyTorch Hub 预训练的 ViT-Large 版本。
- `--suffix` 保持与配置中的 `train_dataset.depth_type` 对应（例如 `metric3d`）。
- 自动移除 padding 并将结果恢复到 480×640、再乘上 `fx/1000` 获得度量深度。

完成深度生成后，可在 `config/rgb_diffusion_pose_clip.yaml` 中通过 `train_dataset.depth_type` / `test.depth_type` 在 `dinov2` 与 `metric3d` 之间切换，用于做对比实验。

- 若要比较 RGB 编码器，可在同一个配置文件的 `rgb_backbone` 块里切换：
  - **dinov2**：将 `name` 设置为 `dinov2_vitb14` 等型号，并把 `local_repo` 指向离线缓存（例如 `checkpoints/hub/facebookresearch_dinov2_main`）。代码会调用 `torch.hub.load(local_repo, model_name, source='local')`，无需联网。
  - **dinov3**：保持与 dinov2 一样的配置方式，同时增加 `weights_path`（本地 `.pth`，如 `checkpoints/hub/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`）。我们会按照 `torch.hub.load(local_repo, hub_model, source='local', weights=weights_path)` 的形式加载官方模型，再把 CLS token 输出映射到 512 维供 FCAM 使用。
  - `image_size` 与 `feature_key` 分别控制裁剪尺寸与抽取的 token，`freeze` 可决定是否训练 ViT。

### 2.6 数据预处理（可选）

如果需要直接复用官方提供的深度恢复结果，可以下载作者预处理好的 `real_test` 数据：

- [real_test (预处理版)](https://drive.google.com/drive/folders/1Vt2ejrx-qymPv0KOENEDdnOkXabmyF_U?usp=sharing)

除此之外，其它数据集也可以使用 `tools/depth_recovery.py` 脚本生成所需的深度文件。

---

## 3. 预训练模型评估

### 3.1 下载预训练模型

1. 下载预训练权重文件：
   - [epoch_300.pth](https://drive.google.com/file/d/1ZDk0nqsekIXFcUOVdxxnP8AbKF8zZWip/view?usp=sharing)

2. 将下载的 `epoch_300.pth` 放置到以下目录：

```bash
mkdir -p log1/rgb_diffusion_pose
# 将 epoch_300.pth 移动到 log1/rgb_diffusion_pose/ 目录
mv epoch_300.pth log1/rgb_diffusion_pose/
```

### 3.2 运行评估

```bash
# 基本评估命令
python test.py --config config/rgb_diffusion_pose.yaml

# 指定 GPU 和 epoch
python test.py --gpus 0 --config config/rgb_diffusion_pose.yaml --test_epoch 300

# 使用真实标签的 mask 进行评估
python test.py --config config/rgb_diffusion_pose.yaml --test_epoch 300 --mask_label

# 只评估（跳过推理，直接使用已有的结果文件）
python test.py --config config/rgb_diffusion_pose.yaml --test_epoch 300 --only_eval
```

### 3.3 评估参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--gpus` | "0" | 使用的 GPU 编号 |
| `--config` | - | 配置文件路径 |
| `--test_epoch` | 210 | 测试使用的模型 epoch |
| `--mask_label` | False | 是否使用真实数据的 mask 标签 |
| `--only_eval` | False | 是否只进行评估（使用已有推理结果） |

### 3.4 评估结果

评估结果将保存在 `log1/rgb_diffusion_pose/eval_epoch300/` 目录下，包括：
- 各类别的位姿估计精度
- 3D IoU 等评估指标

---

## 4. 模型训练

### 4.1 训练命令

```bash
# 基本训练命令（单 GPU）
python train.py --gpus 0 --config config/rgb_diffusion_pose.yaml

# 多 GPU 训练
python train.py --gpus 0,1,2,3 --config config/rgb_diffusion_pose.yaml

# 从 checkpoint 继续训练
python train.py --gpus 0 --config config/rgb_diffusion_pose.yaml --checkpoint_epoch 100
```

### 4.2 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--gpus` | "0" | 使用的 GPU 编号，多 GPU 用逗号分隔 |
| `--config` | - | 配置文件路径 |
| `--checkpoint_epoch` | -1 | 从指定 epoch 恢复训练，-1 表示从头开始 |

### 4.3 配置文件说明

主要配置文件位于 `config/rgb_diffusion_pose.yaml`：

```yaml
# 模型架构
model_arch: diffusion

# 优化器设置
optimizer:
  name: Adam
  lr: 0.01            # 学习率
  betas: [0.5, 0.999]
  weight_decay: 0

# 学习率调度器
lr_scheduler:
  name: StepLR
  step_size: 1
  gamma: 0.5

# 训练设置
max_epoch: 1000                    # 最大训练 epoch
num_mini_batch_per_epoch: 2000     # 每个 epoch 的 mini-batch 数

# 数据加载器
train_dataloader:
  syn_bs: 24          # 合成数据 batch size
  real_bs: 24         # 真实数据 batch size
  num_workers: 48     # 数据加载线程数
```

### 4.4 训练日志与模型保存

- **日志文件**: `log1/rgb_diffusion_pose/training_logger.log`
- **模型保存**: `log1/rgb_diffusion_pose/epoch_*.pth`
- 模型每 10 个 epoch 进行一次验证（可在配置文件中通过 `per_val` 调整）
- 训练信息每 50 次迭代输出一次（可通过 `per_write` 调整）

---

## 5. 常见问题

### Q1: CUDA out of memory
**解决方案**: 减小 batch size，修改 `config/rgb_diffusion_pose.yaml` 中的 `syn_bs` 和 `real_bs`：
```yaml
train_dataloader:
  syn_bs: 12    # 原为 24
  real_bs: 12   # 原为 24
```

### Q2: 找不到数据文件
**解决方案**: 确保数据目录结构正确，数据应该放在项目根目录的 `data` 文件夹下。

### Q3: 模块导入错误
**解决方案**: 确保已正确安装所有依赖，特别是 `gorilla-core`：
```bash
pip install gorilla-core==0.2.5.3
```

### Q4: 如何修改数据模式？
代码支持三种数据模式：
- `Camera`: 仅使用合成数据
- `Real`: 仅使用真实数据  
- `Camera+Real`: 同时使用合成和真实数据（默认）

---

## 快速开始总结

```bash
# 1. 安装环境
conda env create -f environment.yaml
conda activate DIFF6D

# 2. 准备数据（确保 data/ 目录结构正确）

# 3. 下载预训练模型并放到正确位置
mkdir -p log1/rgb_diffusion_pose
# 下载 epoch_300.pth 到 log1/rgb_diffusion_pose/

# 4. 评估预训练模型
python test.py --config config/rgb_diffusion_pose.yaml --test_epoch 300

# 5. 训练自己的模型
python train.py --gpus 0 --config config/rgb_diffusion_pose.yaml
```

---

## 参考资料

- [MonoDiff9D 论文](https://arxiv.org/abs/2504.10433)
- [NOCS 数据集](https://github.com/hughw19/NOCS_CVPR2019)
- [IST-Net (数据处理参考)](https://github.com/CVMI-Lab/IST-Net)
- [Diff9D (基础代码)](https://github.com/CNJianLiu/Diff9D)

