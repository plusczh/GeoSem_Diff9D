## CLIP 文本提示条件扩散 —— 设计文档（实现指南）

### 1. 目标与范围

- **目标**：让 MonoDiff9D 在推理时可接收类别名或自然语言提示，通过 CLIP text embedding 条件化扩散头，提升开放词汇泛化能力。
- **范围**：数据加载、模型特征融合、训练/推理流程、配置项、日志与测试。限定在 10 天内完成并可复现实验；不包含大规模语料训练，仅使用冻结的 OpenCLIP。

### 2. 输入/输出变更

- **新增输入**：每个实例的文本描述（默认使用类别名称，可选自定义 prompt）。
- **模型接口**：`inputs` 字典新增 `text_emb` (float32, [B, 768])。
- **推理 CLI**：`test.py` 增加 `--text_prompt_file` 或 `--use_category_name` 参数；若缺省则回退到类别名称。

### 3. 组件设计

#### 3.1 文本提示生成（Dataset 层）

1. **Prompt 源**

   - `provider/dataset.py` 内维护 `cat_id -> prompt` 映射，默认中文/英文双语言句式（例：“a photo of a ceramic mug with handle”）。
   - 若存在 `data/{CAMERA,Real}/prompt_overrides.json`，则按实例覆盖。
2. **CLIP 编码**

   - 新增 `utils/text_prompt.py`：封装 OpenCLIP 模型加载与缓存。
   - 采用 `open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")`，仅保留 text encoder，设置 `eval()` & `no_grad()`。
   - DataLoader 初始化时调用 `PreloadedTextBank`，将所有 prompt 预先编码成 `torch.FloatTensor`（避免每 step 重新编码）。
   - Dataset `__getitem__` 返回 `ret_dict['text_emb'] = prompt_bank[cat_id]`。
3. **数据并行**

   - 因 text embedding 固定，故可直接搬到 GPU；若内存限制，先存 CPU，`Solver.step` 合并后移动到 `cuda()`。

#### 3.2 模型改动 (`model/rgb_diffusion_pose.py`)

1. **结构调整**

   - 在 `DIFFUSION.__init__` 中新增 `self.text_proj = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 512))`，将 CLIP 向量投影到与 rgb/pts 相同维度。
   - 修改 `forward`：
     ```python
     text_emb = inputs['text_emb']  # [B, 768]
     text_feat = self.text_proj(text_emb)
     condition_emb_init = torch.cat([time_cond, rgb_global, pts_global, text_feat], dim=-1).unsqueeze(1)
     ```
   - FCAM 模块若要求固定通道，需要同步更新其 `in_channels`（从 1408 → 1920）。
2. **文本-几何 Cross Attention**

   - 复用现有 `rgb_to_pts_FCAM`，再新增 `text_to_rgb_FCAM`、`text_to_pts_FCAM` 模块（可复制结构，参数独立），实现三模态互交。
   - 顺序建议：`rgb FSAM -> pts FSAM -> text proj -> text↔rgb FCAM -> text↔pts FCAM -> concat`.
3. **扩散头条件**

   - 在 `pose_s/t/R_mlp` 输入端也拼接 `text_feat`，保证每个头都能利用语义。可通过 `torch.cat([pose_rgb_emb, pose_pts_emb, text_feat], dim=-1)` 实现。
4. **训练无文本回退**

   - 若样本缺 prompt，使用“unknown object”默认 embedding；添加 `cfg.text_cond.dropout_prob`，训练时随机置零 `text_feat`，防止模型过度依赖文本。

#### 3.3 训练流程 (`train.py` & `utils/solver.py`)

- `dataset` 返回的新字段会自动拼进 `data`，但需确保 `torch.cat` 时包括 `text_emb`：
  ```python
  data = {
      'rgb': torch.cat(...),
      'pts': torch.cat(...),
      ...
      'text_emb': torch.cat([syn_data['text_emb'], real_data['text_emb']], dim=0).cuda(non_blocking=True)
  }
  ```
- Loss 逻辑无需修改，仍然基于姿态回归误差。

#### 3.4 推理/评估 (`test.py`)

- 增加解析 prompt 的逻辑：
  - `--text_prompt_file path/to.json`：json 包含 `image_id -> prompt`；
  - `--use_category_name`（默认 True）：调用 dataset 内置映射。
- 推理结果写入 pickle 时附带 `text_prompt` 以便溯源。

#### 3.5 配置项 (`config/rgb_diffusion_pose*.yaml`)

```yaml
text_condition:
  enable: True
  clip_model: ViT-H-14
  pretrained: laion2b_s32b_b79k
  prompt_language: en
  dropout_prob: 0.1
```

- 在 `train.py` 读取 `cfg.text_condition.enable` 决定是否加载 CLIP。
- 可通过命令行覆写 `prompt_language=zh` 实验中文提示。

### 4. 开发计划（建议）

| Day | 工作                                                                 |
| --- | -------------------------------------------------------------------- |
| 1   | 引入 open_clip 依赖，完成 `utils/text_prompt.py`，准备 prompt 映射 |
| 2   | Dataset 层返回 `text_emb`，调试缓存机制                            |
| 3-4 | 模型拼接 text_proj + FCAM 扩展，确保训练跑通                         |
| 5   | 训练小规模实验、验证收敛                                             |
| 6   | CLI / config 清理，日志可视化（监控 text_feat 的范数）               |
| 7-8 | CAMERA/REAL benchmark 复现，记录 ablation（有/无 text）              |
| 9   | 文档与中文核心论文写作素材整理                                       |
| 10  | 组合 Metric-aware 深度实验，形成联合贡献                             |

### 5. 风险与缓解

- **显存压力**：三模态 FCAM 通道增大；可用 `torch.cuda.amp.autocast`、减小 batch 或采用低秩投影。
- **Prompt 质量**：初期只用类别名，后续可人工撰写 richer prompt；若用户想输入自由文本，只需在 `test.py` 提供 CLI。
- **CLIP 版本差异**：OpenCLIP 与原版 CLIP 维度不同，需在 config 中固定，避免 checkpoint 不兼容。

---

若需要我进一步产出 `utils/text_prompt.py` 的骨架或修改 `DIFFUSION` 的具体代码片段，告诉我即可。
