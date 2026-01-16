# Text Embedding 提取分析

## 当前实现分析

### 1. Dataset 层面 (provider/dataset.py)

#### TrainingDataset (单实例场景)
```python
# Line 316-319
text_emb = self.text_prompt_bank.get(self.cat_names[cat_id]).clone()
if self.text_dropout_prob > 0 and np.random.rand() < self.text_dropout_prob:
    text_emb = self.text_prompt_bank.dropout_embedding().clone()
ret_dict['text_emb'] = text_emb.float()  # Shape: [embed_dim] = [1024]
```

#### TestDataset (多实例场景)
```python
# Line 554, 566
all_text_embs.append(self.text_prompt_bank.get(self.cat_names[cat_id]).clone())
ret_dict['text_emb'] = torch.stack([emb.float() for emb in all_text_embs])  # Shape: [N, embed_dim]
```

### 2. 模型层面 (model/rgb_diffusion_pose.py)

```python
# Line 499-517
def _get_text_feat(self, inputs, device):
    text_emb = inputs.get('text_emb', None)
    if text_emb is None:
        text_emb = self.text_zero
    if text_emb.dim() == 1:  # [embed_dim]
        text_emb = text_emb.unsqueeze(0)  # [1, embed_dim]
    text_emb = text_emb.to(device).float()
    
    # Batch size matching
    if text_emb.shape[0] == 1 and inputs['rgb'].shape[0] > 1:
        text_emb = text_emb.expand(inputs['rgb'].shape[0], -1)  # [B, embed_dim]
    
    text_feat = self.text_proj(text_emb)  # [B, 512]
    return text_feat
```

## 潜在问题

### ⚠️ 问题1: 测试集多实例时的维度不匹配

**场景：** 测试集加载了 N 个实例（N > 1），每个实例有自己的 text_emb

- `inputs['text_emb'].shape = [N, 1024]`  (N个实例)
- `inputs['rgb'].shape = [N, 3, 192, 192]`

**代码逻辑：**
```python
if text_emb.dim() == 1:  # False, 因为是 [N, 1024]
    text_emb = text_emb.unsqueeze(0)  # 不执行

# 继续往下
if text_emb.shape[0] == 1 and inputs['rgb'].shape[0] > 1:  # False
    text_emb = text_emb.expand(...)  # 不执行
```

**结果：** ✅ 正确！text_emb 已经是 [N, 1024]，与 rgb 的 batch 维度匹配

### ⚠️ 问题2: 训练集 DataLoader batch 的处理

**场景：** DataLoader 合并多个样本成 batch

- Sample 1: `text_emb = [1024]`
- Sample 2: `text_emb = [1024]`
- Batch: `text_emb = [B, 1024]` (自动 stack)

**代码逻辑：**
```python
if text_emb.dim() == 1:  # False，因为 DataLoader 已经 stack 成 [B, 1024]
    text_emb = text_emb.unsqueeze(0)  # 不执行
```

**结果：** ✅ 正确！DataLoader 的 default_collate 会自动 stack

### ⚠️ 问题3: 推理时单张图片的处理

**场景：** 测试单张图片，只有 1 个实例

- `inputs['text_emb'].shape = [1024]` (可能没有batch维度)

**代码逻辑：**
```python
if text_emb.dim() == 1:  # True
    text_emb = text_emb.unsqueeze(0)  # [1, 1024] ✅
```

**结果：** ✅ 正确处理

## 总结

### ✅ 当前实现是正确的

1. **训练时**: DataLoader 自动 stack，维度为 `[B, 1024]`
2. **测试多实例时**: Dataset 手动 stack，维度为 `[N, 1024]`
3. **推理单实例时**: 手动 unsqueeze，维度变为 `[1, 1024]`

### 💡 建议改进（非必需，但更清晰）

在 `_get_text_feat` 中增加断言，确保维度正确：

```python
def _get_text_feat(self, inputs, device):
    text_emb = inputs.get('text_emb', None)
    if text_emb is None:
        text_emb = self.text_zero
    
    # Ensure 2D: [B, embed_dim]
    if text_emb.dim() == 1:
        text_emb = text_emb.unsqueeze(0)
    elif text_emb.dim() != 2:
        raise ValueError(f"Expected text_emb to be 1D or 2D, got shape {text_emb.shape}")
    
    text_emb = text_emb.to(device).float()
    
    # Match batch size if needed
    if text_emb.shape[0] == 1 and inputs['rgb'].shape[0] > 1:
        text_emb = text_emb.expand(inputs['rgb'].shape[0], -1)
    
    # Sanity check
    assert text_emb.shape[0] == inputs['rgb'].shape[0], \
        f"Batch size mismatch: text_emb {text_emb.shape[0]} vs rgb {inputs['rgb'].shape[0]}"
    
    text_feat = self.text_proj(text_emb)
    return text_feat
```

## 结论

**当前的 text_emb 提取代码没有严重问题**，能够正确处理各种场景。可选的改进是增加断言以提高代码健壮性。

