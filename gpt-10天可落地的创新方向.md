### 10天内可落地的创新方向

- **Metric3D 深度校准 + 扩散重采样**  
  - 依据报告中“单目深度瓶颈与尺度模糊”与“建议引入 Metric3D v2/ZoeDepth”结论，引入 Metric3D v2 作为 DINOv2 伪点云的标定器，先对 `tools/depth_recovery.py` 输出做全局尺度回归，再在 `provider/dataset.py` 里写入 `scale_factor`，训练时让扩散头条件化该因子，可直接减小平移漂移。  
```
72:114:综述调研-开放词汇9D物体姿态估计中的架构融合：MonoDiff9D、Pov9D与OO3D-9D基准的综合分析.md
关键消融洞察 - DINOv2 vs. ZoeDepth vs. Metric3D v2：...Metric3D v2...可进一步减少扩散模型对尺度“猜测”的负担...
```
  - 创新点：提出“Metric-aware Diffusion”，把度量深度校准作为条件噪声注入；实现量：新增 Metric3D 推理脚本、在 `model/rgb_diffusion_pose.py` 拼接尺度编码约 400 行，预计 4 天完成训练复现实验 + 1 天写 ablation。

- **透明/反光物体应急分支**  
  - 报告指出 MonoDiff9D 与 Pov9D 在透明物体上均失效，可在数据加载时用 CLIPSeg/浅层模型检测透明材质，命中后走“StereoPose/MODEST 深度补全 + 扩散回归”流水线，复用 `utils/solver.test_func` 的单样本推理，将补全点云当成 `pts` 输入；额外写一个 `transparency_router` 模块控制。  
```
107:121:综述调研-开放词汇9D物体姿态估计中的架构融合：MonoDiff9D、Pov9D与OO3D-9D基准的综合分析.md
透明物体...需要专门的深度补全...“修复+先验”的组合是目前处理透明物体姿态估计的最优解
```
  - 创新性：提出“透明物体路由 + 扩散”这一开源实现少见；工作量：透明检测+补全脚本 3 天，Solver 中插入路由 1 天，其余时间用于真实玻璃类样本实验。

- **Uni3D 形状先验蒸馏 (Point-text Priors Distillation)**  
  - 依据报告对 Pov9D 形状先验的优势描述，将 Uni3D 冻结提取的全局语义 token 作为教师，向 MonoDiff9D 点云分支蒸馏：在 `model/rgb_diffusion_pose.py` 中并行 forward Uni3D（或采样生成先验点云）得到 512-D token，通过 KL/distillation loss 让 PointNet 输出对齐；同时把 token 接入 FCAM 形成“语义-几何”三模态融合。  
```
92:105:综述调研-开放词汇9D物体姿态估计中的架构融合：MonoDiff9D、Pov9D与OO3D-9D基准的综合分析.md
Pov9D...规范化形状先验生成器...Uni3D 作为开放词汇3D特征
```
  - 创新性：首次把点云基础模型先验蒸馏进扩散 Pose 回归，写到中文核心可定位为“语言条件几何先验蒸馏”；开发：接 Uni3D 推理 2 天，蒸馏 loss & 训练 3 天。

- **文本提示条件扩散头 (CLIP-text Conditioning)**  
  - 借鉴 OV9D 的“文本提示作为通用接口”思想，将物体类别/描述转成 CLIP text embedding，与 RGB/点云特征一起喂入 FCAM；`provider/dataset.py` 中已有 `cat_id`，额外维护一个中文描述词表即可。  
```
78:90:综述调研-开放词汇9D物体姿态估计中的架构融合：MonoDiff9D、Pov9D与OO3D-9D基准的综合分析.md
OV9D...使用自由形式文本提示处理高度模糊类别...
```
  - 创新点：提出“文本调制扩散姿态估计”，可在中文期刊强调开放词汇能力；实现：加载 `open_clip`，在 `DIFFUSION.forward` 拼接 text token 并调参 3~4 天即可完成实验。

- **对称性感知噪声调度 + 多样本采样解码**  
  - 结合 DESIGN 文档中 FCAM 结构，新增“对称 mask”驱动的时间步 reweight：在 `pose_forward_diffusion` 中根据 `sym_info` 调整各轴噪声方差（绕对称轴噪声更大），推理时保留多条采样轨迹并用 `utils/evaluation_utils` 挑选最优。  
```
186:233:model/rgb_diffusion_pose.py
... pose_forward_diffusion ... pose_R_decoder ...
```
  - 亮点：把对称 priors 融入扩散过程本身；实现：修改噪声调度器和推理循环 3 天，增加多样本投票 1 天。

### 实施建议

- 10 天内可以挑选其中 2-3 个组合（如“Metric-aware + 文本条件”或“透明路由 + 对称噪声”），既有工程落地又有理论亮点，足够支撑中文核心的“开放词汇9D姿态估计增强”主题。
- 优先顺序建议：① Metric3D 校准（收益直接且实现快）→ ② 文本条件扩散（论文卖点）→ ③ 透明路由或先验蒸馏（根据时间余量选择）。