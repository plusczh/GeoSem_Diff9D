# Leave-One-Out (LOO) 开放词汇实验指南

## 概述

Leave-One-Out（留一法）是一种验证模型**开放词汇/零样本泛化能力**的实验方法。在 REAL275 数据集的 6 个类别中，每次留出 1 个类别作为"未见类别"，使用剩余 5 个类别训练模型，然后在留出的类别上测试模型的泛化能力。

### 实验设置

- **数据集**: REAL275（6 个类别）
- **类别**: `bottle`, `bowl`, `camera`, `can`, `laptop`, `mug`
- **训练**: 使用 5 个类别的数据
- **测试**: 只在留出的 1 个类别上评估

### 与传统闭集测试的区别

| 特性 | 闭集测试 | LOO 开放词汇测试 |
|------|----------|------------------|
| 训练类别 | 全部 6 类 | 5 类（排除留出类） |
| 测试类别 | 全部 6 类 | 1 类（留出类） |
| 评估目标 | 已见类别性能 | 未见类别泛化能力 |
| 难度 | 较低 | 较高（零样本场景） |

---

## 配置说明

### 配置文件位置

在任意 YAML 配置文件中添加 `leave_one_out` 配置块，例如：

```yaml
# config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml

# Leave-One-Out (LOO) 开放词汇实验配置
leave_one_out:
  enable: True           # 是否启用 LOO 模式
  held_out_category: mug # 留出的类别（训练时排除，测试时只测该类别）
```

### 配置参数详解

| 参数 | 类型 | 说明 |
|------|------|------|
| `enable` | bool | `True` 启用 LOO 模式，`False` 使用标准全类别训练/测试 |
| `held_out_category` | str/list | 留出的类别名称，支持单个或多个类别 |

### 可选类别值

```
bottle  - 瓶子
bowl    - 碗
camera  - 相机
can     - 罐子
laptop  - 笔记本电脑
mug     - 马克杯
```

### 单类别 vs 多类别留出

```yaml
# 单类别留出（推荐）
leave_one_out:
  enable: True
  held_out_category: mug

# 多类别留出（更困难的设置）
leave_one_out:
  enable: True
  held_out_category: [mug, camera]  # 同时留出 mug 和 camera
```

---

## 使用方法

### 方式一：修改配置文件

1. **编辑配置文件**

```yaml
# config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml

leave_one_out:
  enable: True
  held_out_category: mug  # 修改为想要留出的类别
```

2. **运行训练**

```bash
python train.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml
```

3. **运行测试**

```bash
python test.py --gpus 0 --config config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml --test_epoch -1
```

### 方式二：创建独立的 LOO 配置文件

为每个留出类别创建单独的配置文件，便于管理多组实验：

```bash
# 复制基础配置
cp config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml config/loo_mug.yaml

# 修改 loo_mug.yaml 中的配置
# leave_one_out:
#   enable: True
#   held_out_category: mug
```

---

## 完整 LOO 实验流程

要完整评估模型的开放词汇能力，需要对 6 个类别分别进行 LOO 实验：

### 实验矩阵

| 实验编号 | 留出类别 | 训练类别 |
|----------|----------|----------|
| LOO-1 | bottle | bowl, camera, can, laptop, mug |
| LOO-2 | bowl | bottle, camera, can, laptop, mug |
| LOO-3 | camera | bottle, bowl, can, laptop, mug |
| LOO-4 | can | bottle, bowl, camera, laptop, mug |
| LOO-5 | laptop | bottle, bowl, camera, can, mug |
| LOO-6 | mug | bottle, bowl, camera, can, laptop |

### 批量实验脚本

创建以下脚本 `run_all_loo.sh` 来批量运行所有 LOO 实验：

```bash
#!/bin/bash

CATEGORIES=("bottle" "bowl" "camera" "can" "laptop" "mug")
BASE_CONFIG="config/dinov3_pretrained_da3_clip_nocsLoss_all.yaml"
GPU="0"

for cat in "${CATEGORIES[@]}"; do
    echo "=========================================="
    echo "LOO Experiment: held_out = $cat"
    echo "=========================================="
    
    # 创建临时配置
    CONFIG="config/loo_${cat}.yaml"
    cp $BASE_CONFIG $CONFIG
    
    # 修改配置启用 LOO
    sed -i 's/enable: False/enable: True/g' $CONFIG
    sed -i "s/held_out_category: .*/held_out_category: $cat/g" $CONFIG
    
    # 训练
    echo "[Training] Excluding $cat..."
    python train.py --gpus $GPU --config $CONFIG
    
    # 测试
    echo "[Testing] Only testing $cat..."
    python test.py --gpus $GPU --config $CONFIG --test_epoch -1
    
    echo "LOO-$cat completed!"
    echo ""
done

echo "All LOO experiments finished!"
```

---

## 工作原理

### 训练阶段

当 `leave_one_out.enable = True` 时：

1. **TrainingDataset** 会过滤掉 `held_out_category` 指定的类别
2. 每次从图像中选择实例时，只选择有效类别（非留出类别）的实例
3. 如果某张图像只包含留出类别的实例，则跳过该图像

```python
# provider/dataset.py 中的过滤逻辑
if self.valid_cat_ids is not None:
    valid_indices = [i for i, cid in enumerate(gts['class_ids']) 
                     if cid in self.valid_cat_ids]
    if len(valid_indices) == 0:
        # 该图像没有有效类别的实例，跳过
        return self.__getitem__(random_index)
```

### 验证阶段（训练中）

训练过程中的周期性验证（`per_val` 间隔）也会使用 LOO 模式：

- 只在留出类别上评估
- 监控模型对未见类别的泛化能力变化
- 用于选择最佳模型（`best_model.pth`）

### 测试阶段

测试时：

1. **TestDataset** 只处理 `held_out_category` 指定类别的实例
2. 其他类别的实例会被跳过
3. 最终只在留出类别上计算评估指标

---

## 评估指标

LOO 实验使用与标准测试相同的评估指标：

### 主要指标

| 指标 | 说明 |
|------|------|
| **IoU25** | 3D IoU > 25% 的准确率 |
| **IoU50** | 3D IoU > 50% 的准确率 |
| **IoU75** | 3D IoU > 75% 的准确率 |
| **5°, 5cm** | 旋转误差 < 5°，平移误差 < 5cm 的准确率 |
| **10°, 5cm** | 旋转误差 < 10°，平移误差 < 5cm 的准确率 |
| **10°, 10cm** | 旋转误差 < 10°，平移误差 < 10cm 的准确率 |

### 结果汇总

完成所有 6 组 LOO 实验后，计算平均指标：

```
LOO Average = (LOO-bottle + LOO-bowl + LOO-camera + LOO-can + LOO-laptop + LOO-mug) / 6
```

---

## 预期结果与分析

### 典型现象

1. **性能下降**: LOO 设置下的性能通常低于闭集测试，这是正常的
2. **类别差异**: 不同留出类别的结果可能差异较大
   - 形状独特的类别（如 laptop）可能更难泛化
   - 形状常见的类别（如 bottle、bowl）可能更容易泛化
3. **文本条件的重要性**: 启用 CLIP 文本条件时，LOO 性能通常更好

### 结果解读

| LOO 平均指标 | 解读 |
|--------------|------|
| > 20% (10°, 10cm) | 优秀的开放词汇能力 |
| 10-20% (10°, 10cm) | 良好的泛化能力 |
| 5-10% (10°, 10cm) | 一般的泛化能力 |
| < 5% (10°, 10cm) | 泛化能力较弱 |

---

## 常见问题

### Q1: 训练日志显示 "Skipped X images"?

**A**: 这是正常现象。在 LOO 模式下，某些图像可能只包含留出类别的物体，这些图像会被跳过。

### Q2: 测试时某些类别没有结果？

**A**: 检查 `held_out_category` 配置是否正确。测试时只会评估留出的类别。

### Q3: 如何对比 LOO 和闭集结果？

**A**: 
1. 先运行闭集实验（`enable: False`）
2. 再运行 LOO 实验（`enable: True`）
3. 对比两者的指标差距

### Q4: 多 GPU 训练是否支持 LOO？

**A**: 是的，LOO 模式与多 GPU 训练兼容，使用方式相同：

```bash
python train.py --gpus 0,1,2,3 --config config/loo_mug.yaml
```

---

## 参考文献

LOO 实验设置参考了以下开放词汇位姿估计工作：

1. OV9D: Open-Vocabulary Category-Level 9-DoF Object Pose Estimation
2. PoV9D: Point Cloud-Based Open-Vocabulary 9D Object Pose Estimation

---

## 更新日志

- **2026-02-02**: 初始版本，支持 REAL275 数据集的 LOO 实验

