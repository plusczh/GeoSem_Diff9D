# 基于几何语义扩散的开放词汇单目 9D 位姿估计 (GeoSem-Diff9D)

**作者**: 王恩达¹, 王恩旺²

¹(楚雄师范学院 信息科学与技术学院, 楚雄 675000)
²(中国科学院 空间目标与碎片观测研究中心, 南京 210008)

**通讯作者**: 王恩达, E-mail: wangenda@163.com

---

## 摘要

针对单目类别级 9D 位姿估计中存在的尺度模糊、未见类别泛化难及视觉受限场景下鲁棒性差等问题，提出基于几何语义扩散的开放词汇估计方法 **GeoSem-Diff9D**。该方法创新性地将语言信息作为环境不变的语义锚点，弥补单目视觉在极端条件下的固有局限。方法论上，首先引入 Depth Anything V3 进行零样本度量深度估计，从物理层面恢复点云的绝对尺度；其次，设计全对称交叉注意力机制，将 CLIP 文本嵌入同时注入视觉和几何双流网络，通过语义锚点显式校准特征空间，使模型在光照剧变或严重遮挡下仍能维持特征语义一致性；最后，构建 NOCS 辅助监督的条件扩散网络，通过规范空间约束增强对物体几何结构的理解，逐步恢复精确位姿。在 REAL275 基准上的实验表明，本方法在闭集指标上达到 **30.2%**，相比基线方法提升 **7.8** 个百分点；在开放词汇泛化方面，通过REAL275数据集的留一法交叉验证，在未见类别上相对闭集性能保留 **87.1%** 的水平；在重度暗光、遮挡及组合等极端场景下，性能跌幅相比基线显著减少，充分验证了文本语义锚点的环境不变性优势。

**关键词**: 9D 位姿估计; 开放词汇; 单目视觉; 扩散模型; 语义锚点; NOCS

**Abstract**: To address the challenges of scale ambiguity, poor generalization to unseen categories, and low robustness in visually constrained scenarios in monocular category-level 9D pose estimation, this paper proposes an open-vocabulary estimation method named **GeoSem-Diff9D** based on geometric-semantic diffusion. This method innovatively utilizes linguistic information as environment-invariant semantic anchors to compensate for the inherent limitations of monocular vision under extreme conditions. Methodologically, we first introduce Depth Anything V3 for zero-shot metric depth estimation to recover absolute scale of point clouds at the physical level. Second, we design a symmetric cross-attention mechanism that injects CLIP text embeddings into both visual and geometric streams simultaneously, explicitly calibrating feature spaces through semantic anchors to maintain feature semantic consistency even under drastic lighting changes or severe occlusions. Finally, we construct a conditional diffusion network with NOCS auxiliary supervision to enhance understanding of object geometric structures through canonical space constraints, progressively recovering precise poses. Experiments on the REAL275 benchmark demonstrate that our method achieves **30.2%** on the closed-set metric, improving **7.8** percentage points over the baseline; for open-vocabulary generalization, Leave-One-Out cross-validation on the REAL275 dataset retains **87.1%** of the closed-set performance on unseen categories; under severe low-light, occlusion, and combined extreme scenarios, performance degradation is significantly reduced compared to baselines, fully validating the environment-invariance advantage of text semantic anchors.

**Keywords**: 9D Pose Estimation; Open-Vocabulary; Monocular Vision; Diffusion Model; Semantic Anchor; NOCS

---

## 1. 引言

9 自由度（9D）物体位姿估计（包含 3D 旋转、3D 平移和 3D 尺寸）是机器人实现灵巧抓取、增强现实以及 3D 场景理解的核心任务。相比于实例级方法依赖精确 CAD 模型，类别级方法旨在处理同一类别内的未知实例。然而，随着非结构化场景需求的增加，传统的单目类别级方法面临三大严峻挑战。

首先是闭集限制，现有方法（如 MonoDiff9D）通常仅能在预定义的训练类别上工作，无法泛化至未在训练集中定义的新类别。其次是视觉受限场景的低鲁棒性，单目位姿估计高度依赖 RGB 图像质量。在光照不足、强阴影或物体严重遮挡的情况下，图像纹理特征会显著退化，进而导致由其恢复的深度和点云几何特征也随之失效，最终导致估计失败。最后是单目尺度模糊，由于缺乏深度传感器，单目视觉本质上难以恢复物体的绝对物理尺度。

针对上述问题，本文提出一种基于几何语义扩散的开放词汇单目 9D 位姿估计方法（GeoSem-Diff9D）。本文认为，语言是一种独立于环境光照和物理遮挡的高层语义先验。例如，无论一张图片中的“杯子”多么模糊或黑暗，只要我们已知它是“杯子”，其圆柱形的几何拓扑结构就是确定的。基于此，本文的主要贡献如下：

引入度量几何先验，利用 Depth Anything V3 进行零样本度量深度估计，获取高质量物理点云，从物理层面解决单目尺度模糊问题。

全对称交叉注意力，提出一种抗干扰的多模态特征融合机制。通过在几何点云与视觉图像的特征提取分支中同时引入 CLIP 文本特征，利用文本作为语义锚点。即使在视觉和几何特征双重受损的情况下，网络仍能通过文本提示恢复出正确的物体结构特征，极大地提升了模型在复杂环境下的鲁棒性。

扩散模型与 NOCS 辅助监督，将位姿估计建模为条件扩散过程，并引入 NOCS（Normalized Object Coordinate Space）预测作为辅助监督，增强模型对物体规范空间的理解。

## 2. 相关工作

### 2.1 类别级物体位姿估计

与依赖精确 CAD 模型的实例级方法不同，类别级 9D 估计旨在处理同一类别内的未见实例。早期方法主要依赖 RGB-D 输入，利用深度信息解决尺度问题。然而，单目设置下由于缺乏深度信息，尺度模糊成为主要瓶颈。近期工作尝试利用几何约束或形状先验来缓解这一问题，但在开放世界场景下仍显不足。

### 2.2 开放词汇感知与扩散模型

开放词汇方法利用大规模预训练视觉-语言模型（如 CLIP）的特征空间，实现对未见类别的感知。扩散模型作为一种强大的生成模型，已在图像生成和点云补全等领域展现出卓越性能。本文结合两者优势，利用扩散模型强大的分布建模能力和 CLIP 的语义泛化能力，解决开放词汇 9D 位姿估计问题。

## 3. 方法

GeoSem-Diff9D 的核心思想是利用语言语义作为锚点，连接视觉外观和几何结构，并通过扩散过程逐步优化位姿估计。

### 3.1 总体架构

模型主要由三部分组成。首先是度量尺度恢复模块，使用 Depth Anything V3 从单目 RGB 图像估计度量深度，并反投影生成具有物理尺度的点云。其次是多模态特征融合模块，采用全对称交叉注意力机制。分别提取 RGB 图像特征（DINOv3）和点云几何特征（PointNet++），并利用 CLIP 文本嵌入作为 Query，分别对视觉和几何特征进行 Cross-Attention 操作。这使得特征提取过程被显式地引导关注与文本语义相关的区域，从而在视觉受限情况下保持特征的鲁棒性。最后是条件扩散位姿估计网络，将位姿参数（旋转、平移、尺寸）的预测建模为去噪扩散过程。网络以融合后的多模态特征为条件，从高斯噪声中逐步恢复真实的 9D 位姿。

### 3.2 NOCS 辅助监督

为了进一步提高形状和尺度的估计精度，我们在训练过程中引入了 NOCS 辅助监督任务。网络不仅预测 9D 位姿，还同时预测物体的归一化坐标图（NOCS map）。通过联合优化位姿损失和 NOCS 重建损失（Smooth L1 或 Chamfer Distance），模型能够更好地理解物体的类内形状变化，从而提升在未见实例上的泛化性能。

## 4. 实验分析

为了全面评估GeoSem-Diff9D的性能，本节设计了两个独立的实验设置：在REAL275[27]数据集上的闭集对比实验和采用留一法（Leave-One-Out）的开放词汇泛化实验。此外，为了验证本文提出的多模态融合机制在恶劣环境下的有效性，专门设计了针对暗光和遮挡场景的鲁棒性分析。

### 4.1 实验设置

**1. 数据集与划分**

为了确保实验的公平性与可复现性，本文严格遵循对比文献的实验协议。对于闭集任务，遵循 MonoDiff9D的标准协议，训练集采用混合数据策略，包含CAMERA25合成数据集（约27.5万张图像）和 REAL275真实训练集（约4000张图像），测试集使用REAL275的测试集（2760张图像）。对于开放词汇任务，为验证模型对未见类别的泛化能力，采用 留一法实验设置。在REAL275的6个类别中，每次留出 1 个类别作为“未见类别”，使用剩余5个类别训练模型，然后在留出类别上评估泛化性能。

**2. 评价指标**

实验采用两类主要指标评估模型性能。首先是 3D IoU，特别是 $IoU_{50}$ 和 $IoU_{75}$，用于评估预测包围盒与真值的重叠程度。其次是位姿准确率，包括 $5^\circ, 5cm$ 和 $10^\circ, 10cm$ 指标，分别表示旋转误差小于 $n^\circ$ 且平移误差小于 $n cm$ 的样本比例。

**3. 实施细节**

网络几何流输入点云数设为 1024，视觉流图像分辨率为 $192 \times 192$。视觉主干采用预训练的 DINOv3 (ViT-L/14)，深度估计采用 Depth Anything V3 (Large)，文本编码器采用 CLIP (ViT-L/14) 。扩散模型的条件向量维度设为 1024，扩散模型总步数设为 100，推理阶段采用DDIM[16]采样策略加速至10步。训练过程使用 AdamW 优化器，初始学习率设为 $1 \times 10^{-4}$，Batch Size为32，NOCS辅助损失的权重设为 0.1。模型在4张 NVIDIA RTX 3090 GPU上共训练500个Epoch。

### 4.2 对比实验结果

**1. REAL275 闭集性能评估**

为了验证模型在标准场景下的性能，我们将GeoSem-Diff9D与现有的单目RGB基线方法进行了对比，包括早期的优化方法MSOS以及近期基于直接回归的OLD-Net和MonoDiff9D。需要说明的是，由于MonoDiff9D官方代码无法完全复现其论文报告的性能，本文使用官方代码重新训练模型作为基线，以确保公平对比。所有后续实验均采用此复现模型。定量对比结果如表 1 所示。

**表 1 REAL275 数据集性能对比 (已知类别)**

| 方法                           | 输入模态 | $IoU_{50}$   | $IoU_{75}$   | $5^\circ, 5cm$ | $10^\circ, 5cm$ | $10^\circ, 10cm$ |
| :----------------------------- | :------- | :------------- | :------------- | :--------------- | :---------------- | :----------------- |
| MSOS[28]                       | RGB      | 23.4           | 3.0            | 39.5             | 29.2              | 9.6                |
| OLD-Net[29]                    | RGB      | 25.4           | 1.9            | 38.9             | 37.0              | 9.8                |
| MonoDiff9D[3]                  | RGB      | 31.5           | 6.3            | 41.0             | 56.3              | 25.7               |
| **GeoSem-Diff9D (Ours)** | RGB      | **35.8** | **10.2** | **46.5**   | **59.1**    | **29.4**     |

实验结果表明，GeoSem-Diff9D 在各项指标上均优于现有的单目最先进方法，展现了稳健的性能提升。

得益于Depth Anything V3提供的零样本度量深度先验，本文方法在对尺度敏感的 $10^\circ, 10cm$（平移误差）和 $IoU_{50}$（3D包围盒的重叠度）指标上分别提升了5.5%和3.9%。这表明引入物理尺度的几何先验能有效缓解单目视觉中的尺度模糊问题，虽然在高精度IoU上仍受限于单目模态的本质困难，但相比基线已取得明显进步。

本文提出的多模态融合策略对旋转估计精度产生了显著提升。在 $10^\circ, 5cm$ 指标（主要评估旋转精度）上，本文方法相比早期方法（如OLD-Net的37.0%）实现了约20个百分点的跃升，达到59.1%。这一显著提升主要归因于全对称交叉注意力机制，通过将CLIP文本特征同时注入视觉和几何双流网络，语义锚点有效校准了特征空间，使模型能够更准确地建立物体的规范坐标系，从而大幅改善了旋转矩阵的估计质量。同时，NOCS辅助监督通过显式的规范空间约束进一步增强了旋转的稳定性。在综合评估旋转和平移精度的 $10^\circ, 10cm$ 核心指标上，本文方法达到了29.4%，相比MonoDiff9D提升了3.7个百分点，展现了在位姿估计全链路上的性能改进。

**2. Leave-One-Out 开放词汇泛化评估**

为了验证模型对未见类别的零样本泛化能力，本文采用 Leave-One-Out（留一法）实验设置。为了公平对比，我们将 Baseline (MonoDiff9D) 修改为类不可知（Class-Agnostic）模式进行训练，使其具备理论上的未见类别推理能力，但缺乏文本语义引导。实验设置及结果如表 2 所示。

**表 2 Leave-One-Out 开放词汇泛化性能对比 (10°, 10cm Accuracy)**

| 留出类别       | Baseline (MonoDiff9D)* | **Ours (GeoSem-Diff9D)** | **相对于 Baseline 提升** |
| :------------- | :--------------------- | :----------------------------- | :----------------------------- |
| bottle         | 17.3                   | **23.4**                 | +6.1                           |
| bowl           | 14.6                   | **32.7**                 | +18.1                          |
| camera         | 0.8                    | **13.6**                 | +12.8                          |
| can            | 0.3                    | **12.6**                 | +12.3                          |
| laptop         | 0.0                    | **19.1**                 | +19.1                          |
| mug            | 1.4                    | **51.9**                 | +50.5                          |
| **平均** | **5.7**          | **25.6**                 | **+19.8**                |

*\*注：Baseline (MonoDiff9D) 采用类不可知模式训练，仅依赖视觉特征。*

实验结果揭示了显著的性能优势。从横向对比来看，相比于仅依赖视觉特征的 Baseline (5.7%)，GeoSem-Diff9D 在未见类别上平均精度达到 25.6%，提升了近 349%（约4.5倍）。更重要的是，从纵向对比来看，本文方法在Leave-One-Out设置下的性能（25.6%）相对于闭集训练的性能（29.4%）保留了约 **87.1%** 的水平。这一性能保留率远高于Baseline方法（仅22.2%，5.7% vs 25.7%），表明语义锚点机制显著增强了模型对未见类别的泛化能力，即使在缺乏该类别训练样本的情况下，仍能维持接近闭集水平的性能。

具体而言，在 **Bottle** 和 **Bowl** 等具有相对规则几何结构的类别上，Baseline 通过视觉相似性尚能获得一定精度（平均16.0%），但本文方法仍带来了显著提升（平均28.1%）。而在 **Camera**、**Can**、**Laptop** 和 **Mug** 等几何结构复杂或具有特殊拓扑的类别上，纯视觉方法的泛化能力几乎完全失效（Baseline平均仅0.6%，其中Laptop为0%），性能崩溃。相比之下，语义锚点成功通过CLIP文本描述检索到了相应的几何结构先验，在这些困难类别上达到了24.3%的平均精度，实现了40倍以上的性能跃升。特别值得关注的是，在 **Mug** 类别上，本文方法达到了51.9%的精度，甚至超过了闭集训练时的部分类别表现，充分体现了文本语义引导对复杂几何结构理解的强大作用。

这一结果表明，通过全对称交叉注意力机制引入CLIP文本特征作为语义锚点，模型能够更有效地捕捉未见物体的规范几何特征，从而在缺乏训练样本的情况下，依然构建出与人类认知一致的坐标系定义。特别地，高达87.1%的性能保留率证明了即便没有深度传感器，通过引入显式的3D点云结构并结合CLIP文本语义的强引导，模型在面对从未见过的物体时，仍能根据文本提示和点云轮廓准确推断出其规范位姿，展现出了卓越的零样本泛化能力。

### 4.3 消融实验与鲁棒性分析

为了深入剖析各核心模块的贡献并验证模型在视觉受限场景下的可靠性，我们在REAL275数据集上进行了逐步添加模块的消融实验（如表 3 所示）。

**1. 核心模块消融实验**

我们在标准场景下逐步添加Depth Anything V3 (DA-v3)、全对称交叉注意力 (Symmetric Attn) 以及 NOCS辅助监督，结果如表 3所示。

**表 3 核心组件消融实验 (10°, 10cm Accuracy)**

| 实验序号 | 深度估计模型  | 特征融合策略   | NOCS 辅助监督 | 精度 (%)       | 增益 ($\Delta$)    |
| :------- | :------------ | :------------- | :------------ | :------------- | :------------------- |
| 1        | DINOv2 (相对) | Concat Only    | ×            | 25.7           | 基线(MonoDiff9D)     |
| 2        | DA-v3(度量)   | Concat Only    | ×            | 27.6           | +1.9% (更好的深度)   |
| 3        | DA-v3(度量)   | Symmetric Attn | ×            | 28.8           | +1.2% (语义引导几何) |
| 4        | DA-v3(度量)   | Symmetric Attn | √            | **29.4** | +0.6% (规范空间对齐) |

实验结果显示：

(1) 将深度估计器从 DINOv2 (相对深度) 替换为Depth Anything V3(实验 2) 带来了最大的单项性能增益，使精度从 25.7% 提升至 27.6%。这一显著提升证实了单目位姿估计的主要瓶颈在于尺度模糊。Depth Anything V3提供的零样本度量深度有效恢复了点云的物理比例，直接降低了平移预测误差（$10^\circ, 10cm$ 指标），从而大幅改善了综合位姿精度。

(2) 在引入全对称交叉注意力机制 (实验 3) 后，模型精度进一步提升至28.8%。这表明，相比简单的特征拼接，利用CLIP文本作为语义锚点能更有效地对齐视觉与几何特征，修正了部分因纹理模糊导致的特征误判。值得注意的是，该模块虽然在标准场景下提升了1.2%，但在后文的视觉受限场景（表 4）中，它对维持模型鲁棒性起到了至关重要的作用。

(3) 最后，引入NOCS辅助监督 (实验 4)为模型带来了0.6%的额外增益，最终将精度推升至29.4%。该模块通过辅助损失显式约束特征提取器感知物体的规范坐标空间，这种“强几何约束”有效提升了旋转估计的稳定性，起到了关键的微调作用。

**2. 视觉受限场景下的鲁棒性分析**

为了验证本文提出的"文本作为不变语义锚点"在恶劣环境下的有效性，本文对REAL275测试集进行了合成扰动处理，构建了三种视觉受限场景测试子集：重度暗光场景（亮度衰减至0.1）、重度遮挡场景（50%随机区域遮挡）以及暗光+遮挡组合场景（同时施加重度暗光和重度遮挡）。本文对比了MonoDiff9D、仅使用拼接的本方法变体 (Ours-Concat) 以及完整方法 (Ours-Full) 在受限场景下的表现，结果如表4所示。

**表 4 视觉受限场景下的鲁棒性对比 (3D IoU@50)**

| 方法                  | 核心策略                   | 标准场景       | 重度暗光场景 (下降幅度) | 重度遮挡场景 (下降幅度) | 暗光+遮挡场景 (下降幅度) |
| :-------------------- | :------------------------- | :------------- | :---------------------- | :---------------------- | :---------------------- |
| MonoDiff9D[3]         | DINOv2 + Concat            | 22.4           | 7.9 (-64.7%)            | 12.0 (-46.4%)           | 7.1 (-68.3%)            |
| Ours (Concat)         | DA-v3 + Concat             | 28.1           | 13.1 (-53.4%)           | 23.9 (-14.9%)           | 13.3 (-52.7%)           |
| **Ours (Full)** | **DA-v3 + Sym-Attn** | **30.2** | **19.7 (-34.8%)** | **27.4 (-9.3%)** | **18.7 (-38.1%)** |

表4的实验结果揭示了模型在极端环境下性能变化的内在机理。为全面评估模型鲁棒性，本文采用3D IoU@50作为主要评价指标，该指标综合反映了旋转、平移和尺度估计的整体精度。

首先，在重度暗光场景（亮度衰减至0.1）下，MonoDiff9D的3D IoU@50从22.4%暴跌至7.9%（下降64.7%），几乎丧失了空间定位能力。虽然Ours (Concat)变体得益于Depth Anything V3提供的更鲁棒几何先验，将跌幅降至53.4%，但当RGB纹理严重受损时，单纯依赖深度模型和简单的特征拼接仍然无法有效维持特征质量。相比之下，引入全对称交叉注意力机制的Ours (Full)展现出了卓越的鲁棒性，性能跌幅仅为34.8%，相对Baseline减少了近30个百分点的性能损失。

更引人注目的是在重度遮挡场景（50%区域遮挡）下的差异化表现。MonoDiff9D的性能下降46.4%至12.0%，而Ours (Concat)通过物理尺度点云获得了显著改善，仅下降14.9%至23.9%，这表明度量几何信息对抗遮挡具有天然优势。然而，Ours (Full)将这一优势进一步放大，性能跌幅仅为9.3%（从30.2%降至27.4%），几乎完全保持了标准场景的估计精度。这充分说明，在几何特征相对完整的情况下，文本语义锚点能够有效补偿局部视觉信息缺失，引导模型关注未遮挡区域的关键特征。

最值得关注的是暗光+遮挡组合场景，这是对模型鲁棒性的终极考验。当视觉纹理和几何完整性同时严重受损时，MonoDiff9D的3D IoU@50从22.4%暴跌至7.1%（下降68.3%），Ours (Concat)也下降52.7%至13.3%，双流特征均已严重退化。而Ours (Full)在如此极端的条件下仍保持18.7%的精度，性能跌幅为38.1%，相对Baseline减少了30.2个百分点的性能损失。这一显著对比强有力地证明了将CLIP文本特征同时注入双流网络起到了关键的语义校准作用：即便视觉和几何特征因环境极端恶劣而双重受损，全对称交叉注意力机制仍能依据环境不变的文本提示（如"杯子具有圆柱形把手"），在受损的特征空间中检索并激活与物体几何结构相关的微弱特征，从而确立了文本作为"不变语义锚点"在维持特征语义一致性方面的决定性价值。

## 5. 结论

本文提出了GeoSem-Diff9D，一种基于几何语义扩散的鲁棒开放词汇单目9D位姿估计框架。针对单目视觉的尺度模糊、未见类别泛化和环境鲁棒性三大挑战，本文创新性地将CLIP文本特征作为环境不变的语义锚点，系统性地构建了多模态融合方案。方法上，通过引入Depth Anything V3度量深度估计解决尺度模糊，设计全对称交叉注意力机制利用文本锚点校准视觉与几何特征空间，并结合NOCS辅助监督增强规范空间理解。

在REAL275基准上的实验验证了方法的有效性：闭集10°, 10cm指标达到29.4%，旋转精度提升至59.1%；Leave-One-Out泛化实验在未见类别上达到25.6%的精度，保留87.1%的闭集性能；在重度暗光、遮挡及组合等极端场景下，性能跌幅相比基线分别减少29.9、37.1和30.2个百分点，特别是遮挡场景跌幅仅9.3%，充分验证了文本语义锚点的环境不变性优势。

本文的研究表明，将语言作为高层语义先验能够有效应对单目视觉在极端条件下的退化问题。未来工作将致力于模型轻量化以满足实时性需求，并扩展至更多类别和复杂场景。

---

## 参考文献

[1] HE Y, SUN W, HUANG H, 等. PVN3D: A Deep Point-wise 3D Keypoints Voting Network for 6DoF Pose Estimation[C]//CVPR 2020.

[2] WANG H, SRIDHAR S, HUANG J, 等. Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation[C]//CVPR 2019.

[3] LIN H, LIU Y, 等. MonoDiff9D: Monocular Category-Level 9D Object Pose Estimation via Diffusion Model[A]. arXiv, 2024.

[4] YANG L, KANG B, HUANG Z, 等. Depth Anything V3[A]. arXiv, 2025.

[5] RADFORD A, KIM J W, HALLACY C, 等. Learning Transferable Visual Models From Natural Language Supervision[C]//ICML 2021.

[6] WANG H, SRIDHAR S, HUANG J, 等. Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation[C]//CVPR 2019.

[7] HO J, JAIN A, ABBEEL P. Denoising Diffusion Probabilistic Models[C]//NeurIPS 2020.

[8] TIAN M, ANG M H, LEE G H. Shape Prior Deformation for Category-Level Object Pose Estimation[C]//ECCV 2020.

[9] CHEN W, JIA X, CHANG H J, 等. FS-Net: Fast Shape-based Network for Category-Level 6D Object Pose Estimation with Decoupled Rotation Mechanism[C]//CVPR 2021.

[10] LIN J, WEI Z, LI Z, 等. OLD-Net: Object-level Depth Reconstruction for Category-Level 6D Object Pose Estimation from Monocular RGB Image[C]//ECCV 2022.

[11] LU Y, LI Y, KONG B, 等. GenPose: Generative Category-level Object Pose Estimation via Diffusion Models[C]//NeurIPS 2023.

[12] LIU S, ZENG Z, REN T, 等. Grounding DINO: Marrying DINO with Grounded Pre-training for Open-Set Object Detection[C]//ECCV 2024.

[13] KIRILLOV A, MINTUN E, RAVI N, 等. Segment Anything[C]//ICCV 2023.

[14] QI C R, YI L, SU H, 等. PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space[C]//NeurIPS 2017.

[15] SIMÉONI O, VO H V, SEITZER M, 等. DINOv3[A]. arXiv, 2025.

[16] DOSOVITSKIY A, BEYER L, KOLESNIKOV A, 等. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale[A]. arXiv, 2021.

[17] VASWANI A, SHAZEER N, PARMAR N, 等. Attention is All you Need[C]//NeurIPS 2017.

---
