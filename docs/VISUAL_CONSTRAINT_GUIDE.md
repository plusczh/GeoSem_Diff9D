# 视觉受限场景下的鲁棒性分析指南

本指南详细介绍如何使用 MonoDiff9D 进行视觉受限场景下的鲁棒性分析实验。该功能根据论文《基于几何语义扩散的开放词汇单目9D位姿估计》中的鲁棒性分析实验设计实现。

---

## 目录

1. [概述](#1-概述)
2. [支持的视觉受限场景](#2-支持的视觉受限场景)
3. [使用方法](#3-使用方法)
4. [配置详解](#4-配置详解)
5. [实验示例](#5-实验示例)
6. [结果分析](#6-结果分析)

---

## 1. 概述

### 背景

单目位姿估计高度依赖 RGB 图像质量。在光照不足、强阴影或物体严重遮挡的情况下，图像纹理特征会显著退化，导致位姿估计性能下降。本功能通过在测试阶段模拟这些视觉受限场景，评估模型的鲁棒性。

### 核心功能

- **暗光场景模拟**：通过降低图像亮度、应用 gamma 校正和添加噪声，模拟低光照环境
- **遮挡场景模拟**：通过在图像上添加遮挡区域，模拟物体被部分遮挡的情况
- **组合场景**：同时应用暗光和遮挡增强，模拟极端视觉条件

### 文件结构

```
MonoDiff9D/
├── provider/
│   ├── test_augmentation.py    # 视觉受限场景增强模块
│   └── dataset.py              # 数据集（已集成视觉受限支持）
├── test.py                     # 测试入口（已支持命令行参数）
└── config/
    └── *.yaml                  # 配置文件（可配置视觉受限场景）
```

---

## 2. 支持的视觉受限场景

### 2.1 暗光场景 (Low-Light)

模拟光照不足的环境，通过以下技术实现：

| 场景名称 | 亮度因子 | Gamma值 | 噪声水平 | 描述 |
|---------|---------|---------|---------|------|
| `low_light_mild` | 0.5 | 1.5 | 0.01 | 轻度暗光，类似傍晚或室内弱光 |
| `low_light_moderate` | 0.3 | 2.0 | 0.02 | 中度暗光，类似阴天室内或夜间微弱照明 |
| `low_light_severe` | 0.1 | 2.5 | 0.03 | 重度暗光，类似极弱光源环境 |

**技术原理**：
- **亮度因子**：直接缩放像素值，值越小越暗
- **Gamma 校正**：γ > 1 使暗部更暗，增强暗光效果
- **噪声添加**：模拟低光照下传感器噪声

### 2.2 遮挡场景 (Occlusion)

模拟物体被部分遮挡的情况：

| 场景名称 | 遮挡比例 | 遮挡块数 | 遮挡类型 | 描述 |
|---------|---------|---------|---------|------|
| `occlusion_mild` | 15% | 2 | 矩形 | 轻度遮挡，小范围局部遮挡 |
| `occlusion_moderate` | 30% | 3 | 矩形 | 中度遮挡，常见的部分遮挡场景 |
| `occlusion_severe` | 50% | 5 | 随机多边形 | 重度遮挡，大面积复杂遮挡 |

**遮挡类型**：
- `rect`: 矩形遮挡块
- `ellipse`: 椭圆形遮挡块
- `random`: 随机多边形遮挡块

### 2.3 组合场景 (Combined)

同时应用暗光和遮挡增强：

| 场景名称 | 暗光配置 | 遮挡配置 | 描述 |
|---------|---------|---------|------|
| `combined_moderate` | 中度暗光 | 中度遮挡 | 综合挑战性场景 |
| `combined_severe` | 重度暗光 | 重度遮挡 | 极端挑战性场景 |

---

## 3. 使用方法

### 3.1 命令行方式（推荐）

使用 `--visual_constraint` 参数指定测试场景：

```bash
# 基准测试（无视觉受限）
python test.py --config config/your_config.yaml

# 使用预设场景
python test.py --config config/your_config.yaml --visual_constraint low_light_moderate
python test.py --config config/your_config.yaml --visual_constraint occlusion_moderate
python test.py --config config/your_config.yaml --visual_constraint combined_severe

# 显式指定正常场景
python test.py --config config/your_config.yaml --visual_constraint normal
```

### 3.2 自定义参数

可以通过额外的命令行参数自定义视觉受限配置：

```bash
# 自定义暗光参数
python test.py --config config/your_config.yaml \
    --visual_constraint low_light_moderate \
    --low_light_brightness 0.2 \
    --low_light_gamma 2.5

# 自定义遮挡参数
python test.py --config config/your_config.yaml \
    --visual_constraint occlusion_moderate \
    --occlusion_ratio 0.4 \
    --occlusion_num 4

# 组合自定义参数
python test.py --config config/your_config.yaml \
    --visual_constraint combined_moderate \
    --low_light_brightness 0.25 \
    --occlusion_ratio 0.35
```

### 3.3 配置文件方式

在 YAML 配置文件的 `test` 部分添加 `visual_constraint` 配置：

```yaml
test:
  img_size: 192
  sample_num: 1024
  depth_type: da3
  
  # 方式一：使用预设场景名称
  visual_constraint: low_light_moderate
  
  # 方式二：自定义配置（取消注释使用）
  # visual_constraint:
  #   low_light:
  #     enable: true
  #     brightness_factor: 0.3
  #     gamma: 2.0
  #     noise_level: 0.02
  #   occlusion:
  #     enable: true
  #     occlusion_ratio: 0.3
  #     num_occlusions: 3
  #     occlusion_type: rect
  #     occlusion_color: [0, 0, 0]
```

---

## 4. 配置详解

### 4.1 暗光配置参数

| 参数 | 类型 | 范围 | 默认值 | 说明 |
|-----|------|-----|--------|------|
| `enable` | bool | - | false | 是否启用暗光增强 |
| `brightness_factor` | float | 0.0-1.0 | 0.3 | 亮度因子，越小越暗 |
| `gamma` | float | >0 | 2.0 | Gamma校正值，>1变暗 |
| `noise_level` | float | 0.0-0.1 | 0.02 | 噪声标准差 |

### 4.2 遮挡配置参数

| 参数 | 类型 | 范围 | 默认值 | 说明 |
|-----|------|-----|--------|------|
| `enable` | bool | - | false | 是否启用遮挡增强 |
| `occlusion_ratio` | float | 0.0-1.0 | 0.3 | 遮挡面积占比 |
| `num_occlusions` | int | ≥1 | 3 | 遮挡块数量 |
| `occlusion_type` | str | rect/ellipse/random | rect | 遮挡形状类型 |
| `occlusion_color` | tuple/str | BGR或'random' | (0,0,0) | 遮挡块颜色 |

### 4.3 命令行参数

| 参数 | 说明 |
|-----|------|
| `--visual_constraint` | 视觉受限场景名称或 'normal' |
| `--low_light_brightness` | 覆盖暗光亮度因子 |
| `--low_light_gamma` | 覆盖暗光gamma值 |
| `--occlusion_ratio` | 覆盖遮挡比例 |
| `--occlusion_num` | 覆盖遮挡块数量 |

---

## 5. 实验示例

### 5.1 完整的鲁棒性对比实验

以下脚本执行完整的鲁棒性对比实验：

```bash
#!/bin/bash

CONFIG="config/your_config.yaml"

echo "=== 鲁棒性分析实验 ==="

# 1. 基准测试（正常场景）
echo ">>> Running baseline (normal)..."
python test.py --config $CONFIG --visual_constraint normal

# 2. 暗光场景测试
echo ">>> Running low-light tests..."
python test.py --config $CONFIG --visual_constraint low_light_mild
python test.py --config $CONFIG --visual_constraint low_light_moderate
python test.py --config $CONFIG --visual_constraint low_light_severe

# 3. 遮挡场景测试
echo ">>> Running occlusion tests..."
python test.py --config $CONFIG --visual_constraint occlusion_mild
python test.py --config $CONFIG --visual_constraint occlusion_moderate
python test.py --config $CONFIG --visual_constraint occlusion_severe

# 4. 组合场景测试
echo ">>> Running combined tests..."
python test.py --config $CONFIG --visual_constraint combined_moderate
python test.py --config $CONFIG --visual_constraint combined_severe

echo "=== All experiments completed ==="
```

### 5.2 自定义参数扫描实验

```bash
#!/bin/bash

CONFIG="config/your_config.yaml"

# 暗光亮度因子扫描
for brightness in 0.1 0.2 0.3 0.4 0.5; do
    echo "Testing brightness_factor=$brightness"
    python test.py --config $CONFIG \
        --visual_constraint low_light_moderate \
        --low_light_brightness $brightness
done

# 遮挡比例扫描
for ratio in 0.1 0.2 0.3 0.4 0.5; do
    echo "Testing occlusion_ratio=$ratio"
    python test.py --config $CONFIG \
        --visual_constraint occlusion_moderate \
        --occlusion_ratio $ratio
done
```

### 5.3 单次测试示例

```bash
# 测试中度暗光场景
python test.py \
    --config config/rgb_diffusion_pose_dinov3_pretrained_da3_clip.yaml \
    --gpus 0 \
    --visual_constraint low_light_moderate

# 测试重度遮挡场景
python test.py \
    --config config/rgb_diffusion_pose_dinov3_pretrained_da3_clip.yaml \
    --gpus 0 \
    --visual_constraint occlusion_severe

# 测试组合极端场景
python test.py \
    --config config/rgb_diffusion_pose_dinov3_pretrained_da3_clip.yaml \
    --gpus 0 \
    --visual_constraint combined_severe
```

---

## 6. 结果分析

### 6.1 输出目录结构

测试结果会保存在带有场景后缀的目录中：

```
log1/<exp_name>/
├── eval_epoch-1/                        # 正常场景结果
├── eval_epoch-1_low_light_moderate/     # 中度暗光结果
├── eval_epoch-1_occlusion_moderate/     # 中度遮挡结果
├── eval_epoch-1_combined_severe/        # 重度组合场景结果
├── test_epoch-1_logger.log              # 正常场景日志
├── test_epoch-1_low_light_moderate_logger.log  # 暗光场景日志
└── ...
```

### 6.2 日志分析

测试日志中会包含视觉受限场景信息：

```
2024-01-25 18:17:36 - => Visual constraint testing enabled: combined_severe
[TestDataset] Visual constraint: enabled (preset scenario: combined_severe)
```

### 6.3 性能对比分析

建议整理结果到表格进行对比分析：

| 场景 | IoU50 | IoU75 | 5°2cm | 5°5cm | 10°2cm | 10°5cm |
|-----|-------|-------|-------|-------|--------|--------|
| Normal | - | - | - | - | - | - |
| Low-Light Mild | - | - | - | - | - | - |
| Low-Light Moderate | - | - | - | - | - | - |
| Low-Light Severe | - | - | - | - | - | - |
| Occlusion Mild | - | - | - | - | - | - |
| Occlusion Moderate | - | - | - | - | - | - |
| Occlusion Severe | - | - | - | - | - | - |
| Combined Moderate | - | - | - | - | - | - |
| Combined Severe | - | - | - | - | - | - |

### 6.4 关键指标

- **性能跌幅**：(正常场景性能 - 受限场景性能) / 正常场景性能 × 100%
- **鲁棒性评估**：性能跌幅越小，鲁棒性越好

---

## 7. 代码集成

### 7.1 在自定义代码中使用

```python
from provider.test_augmentation import TestAugmentation, create_test_augmentation

# 使用预设场景
augmentor = create_test_augmentation(scenario='low_light_moderate')

# 使用自定义配置
config = {
    'low_light': {
        'enable': True,
        'brightness_factor': 0.25,
        'gamma': 2.2,
        'noise_level': 0.015
    },
    'occlusion': {
        'enable': True,
        'occlusion_ratio': 0.35,
        'num_occlusions': 4,
        'occlusion_type': 'rect'
    }
}
augmentor = TestAugmentation(config)

# 应用增强
import cv2
image = cv2.imread('image.png')
image_rgb = image[:, :, ::-1].copy()  # BGR -> RGB
augmented = augmentor(image_rgb)
```

### 7.2 获取所有可用场景

```python
from provider.test_augmentation import get_available_scenarios

scenarios = get_available_scenarios()
print(scenarios)
# ['normal', 'low_light_mild', 'low_light_moderate', 'low_light_severe',
#  'occlusion_mild', 'occlusion_moderate', 'occlusion_severe',
#  'combined_moderate', 'combined_severe']
```

---

## 8. 注意事项

1. **GPU 内存**：视觉受限增强在 CPU 上进行，不影响 GPU 内存使用
2. **测试时间**：增强处理会略微增加测试时间（约 5-10%）
3. **随机性**：遮挡位置具有随机性，建议多次运行取平均值
4. **图像保存**：增强后的图像会保存在结果中，可用于可视化分析

---

## 9. 常见问题

### Q1: 如何禁用视觉受限测试？

使用 `--visual_constraint normal` 或在配置文件中设置 `visual_constraint: null`。

### Q2: 遮挡颜色如何设置为随机？

```yaml
occlusion:
  occlusion_color: random
```

### Q3: 如何同时测试多个场景？

使用脚本循环调用，见 [5.1 完整的鲁棒性对比实验](#51-完整的鲁棒性对比实验)。

### Q4: 测试结果保存在哪里？

结果保存在 `log1/<exp_name>/eval_epoch<N>_<scenario>/` 目录下。

---

## 参考

- 论文：《基于几何语义扩散的开放词汇单目9D位姿估计》
- 代码：`provider/test_augmentation.py`

