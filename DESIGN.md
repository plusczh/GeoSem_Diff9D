# MonoDiff9D 设计说明

本说明面向需要理解或扩展 MonoDiff9D 的工程人员，覆盖架构、数据流、模型、训练/推理逻辑、配置与扩展点。MonoDiff9D 以 Diff9D 为基础，引入扩散模型和 LVM（DINOv2）深度恢复，实现单目 RGB 输入的类别级 9D 姿态估计（平移、缩放、旋转 + 对称性处理）。

---

## 1. 系统定位与目标

- **输入**：单帧 RGB、Mask-RCNN 提供的实例框/分割，以及经 LVM 推理得到的深度。
- **输出**：每个实例的 3×3 旋转矩阵、尺度向量和绝对平移（构成 9D 信息）。
- **关键特性**：RGB 与点云双编码、FSAM/FCAM 融合模块、DDPM/ DDIM 扩散建模、相对尺度/对称性处理、合成+真实双源协同训练。

---

## 2. 高层架构概览

```
数据下载/整理 ─┬─> tools/depth_recovery.py 生成 *_dinov2_depth.npy
               │
               └─> provider.TrainingDataset / TestDataset
                        │ (RGB, 深度, mask, 点云, 标签)
                        ▼
                 torch DataLoader (syn + real)
                        │
                        ▼
        model.rgb_diffusion_pose.DIFFUSION (ResNet18 + PointNet + FSAM/FCAM + 扩散头)
                        │
            utils.solver.Solver（优化、调度、日志）
                        │
                        ├─> 训练：log1/{exp}/training_logger.log, TensorBoard
                        └─> 评估：test.py + utils.evaluation_utils 产出指标
```

---

## 3. 代码结构速览

| 目录/文件                  | 说明                                         |
| -------------------------- | -------------------------------------------- |
| `config/`                | YAML 配置（超参、数据、调度等）              |
| `model/`                 | DIFFUSION 主体、特征融合网络、PointNet、损失 |
| `provider/`              | 数据集、增强、数据工具                       |
| `utils/`                 | solver、scheduler、评估工具、可视化等        |
| `tools/`                 | 深度恢复脚本、可视化辅助                     |
| `train.py` / `test.py` | 训练与推理入口                               |
| `USAGE_GUIDE.md`         | 环境、数据、命令的操作手册                   |

---

## 4. 数据准备与预处理

### 4.1 数据来源

- NOCS CAMERA / Real（合成与真实）、Wild6D、官方提供的 segmentation results 与 obj_models。
- 结构：`data/{CAMERA, Real, obj_models, gts, segmentation_results, ...}`，详见 `USAGE_GUIDE.md`。

### 4.2 列表与标注生成

`data_processing.py` 负责：

- 扫描 `data/Camera`、`data/Real` 目录，写出 `*_list_all.txt` 与过滤后的 `*_list.txt`，供 `TrainingDataset` 在 `reset()` 时重采样。
- 为每帧生成 `_label.pkl`，其中包含 `class_ids`、`model_list`、`rotations`、`translations`、`scales` 等训练所需字段。
- CAMERA 数据通过 `align_nocs_to_depth` 进行 Umeyama 对齐，Real 数据则使用 `cv2.solvePnP` 做姿态回归。

```
163:266:data_processing.py
        depth = load_depth(img_full_path)
        masks, coords, class_ids, instance_ids, model_list, bboxes, sizes = process_data(...)
        scales, rotations, translations, ... = align_nocs_to_depth(...)
        gts['rotations'] = rotations.astype(np.float32)
        gts['translations'] = translations.astype(np.float32)
        with open(img_full_path + '_label.pkl', 'wb') as f:
            cPickle.dump(gts, f)
```

在正式训练前，务必保证上述列表与标注存在，否则 `provider/dataset.py` 会直接报错。

### 4.3 LVM 深度恢复

`tools/depth_recovery.py` 使用 DINOv2 + mmengine depther 以零样本方式生成 `.npy` 深度文件，后续数据集直接读取：

```
75:156:tools/depth_recovery.py
backbone_arch = backbone_archs[BACKBONE_SIZE]
backbone_name = f"dinov2_{backbone_arch}"

backbone_model = torch.hub.load(repo_or_dir="/home/yhh/.cache/torch/hub/facebookresearch_dinov2_main", model=backbone_name, source='local')
backbone_model.eval()
backbone_model.cuda()
...
model = create_depther(
    cfg,
    backbone_model=backbone_model,
    backbone_size=BACKBONE_SIZE,
    head_type=HEAD_TYPE,
)
load_checkpoint(model, head_checkpoint_url, map_location="cpu")
model.eval()
model.cuda()
...
result = model.whole_inference(batch, img_meta=None, rescale=True)
depth_image = render_depth(result.squeeze().cpu())
np.save(depth_path,result.cpu())
```

生成的 `*_dinov2_depth.npy` 与 RGB 同目录存放，供 `TrainingDataset` 使用。

---

## 5. 数据加载与增强

### 5.1 `TrainingDataset`

- 支持 `syn`（CAMERA）与 `real_withLabel`（Real）两种 data_type，自动读取对应 list、相机内参与模型库。
- 可按 `per_obj` 缓存、筛选特定类别，提高少数类采样。
- `num_img_per_epoch` + `reset()` 控制每个 epoch 的图像池，便于与 `num_mini_batch_per_epoch` 对齐。
- DINO 深度载入与空洞填充、bbox 裁剪、点云重建、RGB 归一化/抖动。

```
163:238:provider/dataset.py
def __getitem__(self, index):
    img_path = os.path.join(self.data_dir, self.img_list[self.img_index[index]])
    if self.data_type == 'syn' and self.use_composed_img:
        depth = load_composed_depth(img_path)
    else:
        depth = np.load(img_path + '_dinov2_depth.npy')
        depth = depth.squeeze(0).squeeze(0)
    ...
    mask = cv2.imread(img_path + '_mask.png')[:, :, 2]
    ...
    pts2 = depth.copy()
    pts0 = (self.xmap - cam_cx) * pts2 / cam_fx
    pts1 = (self.ymap - cam_cy) * pts2 / cam_fy
    pts = np.transpose(np.stack([pts0, pts1, pts2]), (1,2,0)).astype(np.float32)
    pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :]
    ...
    rgb = cv2.imread(img_path + '_color.png')[:, :, :3]
    rgb = rgb[:, :, ::-1]
    ...
    rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
    rgb = self.colorjitter(Image.fromarray(np.uint8(rgb)))
    rgb = self.transform(np.array(rgb))
```

### 5.2 标注与增强

- 返回点云、RGB、小批量索引、类别、CAD 模型点、对称信息、旋转/平移/尺度 GT。
- 若 `use_shape_aug` 为真，根据概率执行 bounding-box 拉伸、RT 扰动、噪声、非线性形变等多种点云增强：

```
245:303:provider/dataset.py
        if self.data_type == 'syn' or self.data_type == 'real_withLabel':
            model = self.models[gts['model_list'][idx]].astype(np.float32)
            translation = gts['translations'][idx].astype(np.float32)
            rotation = gts['rotations'][idx].astype(np.float32)
            size = gts['scales'][idx] * gts['sizes'][idx].astype(np.float32)
            ...
            ret_dict['model'] = torch.FloatTensor(model)
            ret_dict['qo'] = torch.FloatTensor(qo)
            ret_dict['translation_label'] = torch.FloatTensor(translation)
            ret_dict['rotation_label'] = torch.FloatTensor(rotation)
            ret_dict['size_label'] = torch.FloatTensor(size)
            sym_info = self.get_sym_info(self.id2cat_name[str(cat_id + 1)], mug_handle=1)
            ret_dict['sym_info'] =  torch.IntTensor(sym_info).long()
            if self.use_shape_aug:
                bb_aug, rt_aug_t, rt_aug_R = self.generate_aug_parameters()
                ...
                PC_da, gt_R_da, gt_t_da, gt_s_da, model_point, PC_nocs = data_augment(...)
                ret_dict['pts'] = PC_da
                ret_dict['rotation_label'] = gt_R_da
                ret_dict['translation_label'] = gt_t_da
                ret_dict['size_label'] = gt_s_da
```

### 5.3 `TestDataset`

- 读取 `segmentation_results/.../results_*.pkl`，并按 Mask-RCNN 预测重建点云；支持 CAMERA-only / CAMERA+Real / ImageNet 三种检测来源（通过注释切换）。
- `utils/solver.test_func` 会逐样本写出推理结果（Pickle），供 `utils.evaluation_utils` 计算 mAP、3D IoU、Degree/CM 等组合指标。

---

## 6. 模型设计

### 6.1 编码与融合

- RGB 分支：ResNet18（移除 FC）输出 512-D 全局特征。
- 点云分支：PointNetfeat（含 STN3d、STNkd）输出 512-D。
- FSAM（Self-Attention Module）强化单模态，FCAM（Cross-Attention Module）实现跨模态特征交换，最后拼接时间嵌入形成 1×1408 条件序列。

### 6.2 扩散头

- 对 size、translation、rotation 分别构建 7 层条件 FCAM + concat + MLP 解码器。
- 训练时，以 GT 及随机噪声，通过 `DDPMScheduler.add_noise` 得到 diffused target，模型回归噪声；推理时用 `DDIMScheduler` 逆扩散 2 步生成姿态。

```
50:189:model/rgb_diffusion_pose.py
class DIFFUSION(nn.Module):
    def __init__(self):
        super(DIFFUSION, self).__init__()
        self.rgb_cam_extractor = models.resnet18(...)
        self.pts_mlp = PointNetfeat()
        self.time_cond = time_cond()
        self.rgb_FSAM = rgb_FSAM()
        self.pts_to_rgb1 = pts_to_rgb_FCAM1()
        ...
        self.pose_s_mlp = pose_s_mlp()
        self.denoise_s_net_FCAM1 = pose_s_condition_FCAM1()
        ...
        self.pose_s_decoder = pose_s_decoder()
        self.pose_t_mlp = pose_t_mlp()
        ...
        self.pose_R_decoder = pose_R_decoder()
        self.max_step_size = 1000

    def forward(self, inputs):
        rgb = inputs['rgb']; pts = inputs['pts']
        rgb_global = self.rgb_cam_extractor(rgb)
        pts = pts - torch.mean(pts, 1, keepdim=True)
        pts_global = self.pts_mlp(pts.permute(0, 2, 1))
        ...
        if self.training:
            diffusion_steps = torch.randint(0, self.max_step_size, (b,), device='cuda').long()
            time_cond = self.time_cond(diffusion_steps.float())
            diff_s, diff_t, diff_R = pose_forward_diffusion(...)
            condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1).unsqueeze(1)
            ...
            pred_delta_s = self.pose_s_decoder(pose_s_emb_7)
            ...
            pred_delta_R = self.pose_R_decoder(pose_R_emb_7).reshape(b, 3, 3)
            end_points['pred_size1'] = pred_delta_s
            ...
        else:
            sample_s, sample_t, sample_R = pose_guassian(b)
            for i, t in enumerate(ddim_scheduler.timesteps):
                time_cond = self.time_cond(torch.full((b,), t, dtype=torch.float).cuda())
                ...
                sample_s = ddim_scheduler.step(pred_delta_s, t, sample_s).prev_sample
```

### 6.3 损失

- `SupervisedLoss` 仅封装 `PoseDis`（对 s/t/R L2 距离求和），分 `syn`、`real` 两个实例，Solver 以 batch 加权平均。

---

## 7. 训练与优化流程

### 7.1 入口与配置

- `train.py` 解析 CLI（GPU、配置、checkpoint），通过 `gorilla.Config` 加载 YAML，设置 log 目录与随机种子。
- 根据 `cfg.model_arch` 创建模型，可选加载 `world_enhancer` 冻结部分参数。
- 同时实例化合成/真实数据集，batch size 支持独立配置；`data_mode` 允许 `Camera`、`Real`、`Camera+Real` 三种组合。

```
74:185:train.py
    if cfg.model_arch == "diffusion":
        from model.rgb_diffusion_pose import DIFFUSION, SupervisedLoss
        model = DIFFUSION()
    ...
    loss_syn = SupervisedLoss(cfg).cuda()
    loss_real = SupervisedLoss(cfg).cuda()
    data_mode = cfg.get("data_mode", "Camera+Real")
    if "Camera" in data_mode:
        syn_dataset = TrainingDataset(...)
        syn_dataloader = torch.utils.data.DataLoader(...)
    if "Real" in data_mode:
        real_dataset = TrainingDataset(..., data_type='real_withLabel', ...)
        real_dataloader = torch.utils.data.DataLoader(...)
    Trainer = Solver(model=model, data_mode=data_mode, loss=loss,
                     dataloaders={"syn": syn_dataloader, "real": real_dataloader},
                     logger=logger, cfg=cfg, start_epoch=start_epoch, start_iter=start_iter)
    Trainer.solve()
```

### 7.2 Solver 逻辑

- `utils.solver.Solver` 继承 `gorilla.solver.BaseSolver`，负责优化器、循环学习率（CyclicLR）、BN momentum 调度、日志与 TensorBoard。
- 每个 epoch 内同时重置 syn/real dataset，`zip()` 迭代两个 dataloader，确保每一步都包含双域样本。
- `step()` 将 syn + real 样本拼接送入模型，再拆分 loss；兼容只在合成数据上训练的模式（被注释保留）。

```
18:261:utils/solver.py
class Solver(gorilla.solver.BaseSolver):
    def __init__(...):
        self.optimizer = optim.Adam(self.model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
        self.lr_scheduler = optim.lr_scheduler.CyclicLR(...)
        self.bnm_scheduler = BNMomentumScheduler(...)

    def train(self):
        self.dataloaders["syn"].dataset.reset()
        self.dataloaders["real"].dataset.reset()
        for syn_data, real_data in zip(self.dataloaders["syn"], self.dataloaders["real"]):
            if self.lr_scheduler is not None:
                self.lr_scheduler.step(self.iter)
            if self.bnm_scheduler is not None:
                self.bnm_scheduler.step(self.iter)
            self.optimizer.zero_grad()
            loss, dict_info_step = self.step(syn_data, real_data, mode)
            loss.backward()
            self.optimizer.step()
            ...

    def step(self, syn_data, real_data, mode):
        data = {
            'rgb': torch.cat([syn_data['rgb'], real_data['rgb']], dim=0),
            'pts': torch.cat([syn_data['pts'], real_data['pts']], dim=0),
            ...
        }
        end_points = self.model(data)
        for key in end_points:
            syn_data[key] = end_points[key][0:b1]
            real_data[key] = end_points[key][b1:]
        loss_syn = self.loss['syn'](syn_data)
        loss_real = self.loss['real'](real_data)
        loss_all = (loss_syn * b1 + loss_real * b2) / (b1+b2)
```

### 7.3 日志与 checkpoint

- 每 `per_write` iteration 输出一次训练指标，并写入 TensorBoard。
- 每 20 epoch 保存一次 checkpoint；`per_val` 可配置评估周期（默认 10）。
- 学习率在 100 epoch 后按 0.8^k 衰减 + 重新构建 CyclicLR。

---

## 8. 推理与评估

- `test.py` 与训练入口类似，加载模型权重后构造 `TestDataset`，逐样本运行 `utils.solver.test_func`。
- `test_func` 负责：
  - 将原始检测 / GT 信息写入 result；
  - 如果包含 RGB/点云，则通过模型推理得到 translation/size/rotation，构造 4×4 sRT；
  - 将预测结果保存为 Pickle，用于离线评估或可视化。
- `utils.evaluation_utils.evaluate` 读取所有 Pickle，计算基于 IoU、角度、平移的组合 mAP，并可在 `draw_box_to_image` 中渲染投影框。
- `test.py` 支持 `--mask_label`（使用真实 mask）、`--only_eval`（只评估既有结果）。

---

## 9. 配置与实验管理

主要配置集中于 `config/rgb_diffusion_pose.yaml`：

```
1:65:config/rgb_diffusion_pose.yaml
model_arch: diffusion
freeze_world_enhancer: False
optimizer:
  name : Adam
  lr   : 0.01
  betas: [0.5, 0.999]
lr_scheduler:
  name: StepLR
bn:
  bn_momentum: 0.9
  bn_decay: 0.5
  decay_step: 4000
max_epoch : 1000
num_mini_batch_per_epoch: 2000
train_dataset:
  img_size: 192
  sample_num: 1024
  use_shape_aug: True
  aug_bb_pro: 0.3
train_dataloader:
  syn_bs: 24
  real_bs: 24
  num_workers: 48
test:
  img_size: 192
  sample_num: 1024
rd_seed: 1
per_val: 10
per_write: 50
```

`gorilla.Config` 支持任何 YAML 字段的动态访问，可在命令行切换配置文件或通过 `cfg.get()` 设置可选字段，例如 `data_mode`、`world_enhancer_weights`。

日志与模型默认保存在 `log1/{exp_name}/`，包括 `training_logger.log`、`epoch_*.pth`、TensorBoard 事件与测试输出。

---

## 10. 工具与可视化

- `tools/depth_recovery.py`：生成零样本深度地图 + 可视化 PNG。
- `tools/visual_points.py`：基于 Open3D 的点云可视化，用于调试数据增强或推理结果。
- `utils/vis_utils.py` + `draw_box_to_image`：在真实图像上叠加 3D 框，验证预测质量。
- `tools/tsne.py`（未展示）：可用于嵌入可视化。

---

## 11. 依赖与运行环境

- 推荐环境：Ubuntu 20.04 + Python 3.8.15 + CUDA 11.3 + PyTorch 1.12。
- 主要三方库：`gorilla-core`（配置/日志/solver 抽象）、`diffusers`（调度器）、`torchvision`、`open3d`、`mmcv/mmengine`（深度估计）、`tensorboardX`、`opencv-python`、`timm`、`einops`。
- 完整依赖见 `environment.yaml`，也可按 `USAGE_GUIDE.md` 使用 Conda 快速创建环境。

---

## 12. 扩展与自定义建议

1. **新数据集/类别**

   - 在 `data/` 按 README 结构整理；若类别不同，需要调整 `cat_names`、`sym_ids` 与 `obj_models`。
   - 可通过 `per_obj` 参数聚焦于单一类别（例如专项微调）。
2. **数据增强策略**

   - `config.train_dataset` 中调节各类概率（`aug_bb_pro` 等），或在 `provider/data_augmentation.py` 中新增自定义操作。
3. **模型模块化替换**

   - 可将 ResNet18 替换为更强编码器（修改 `rgb_cam_extractor`）；
   - 若要引入点云 Transformer，可在 `model/rgb_diffusion_pose.py` 中替换 `PointNetfeat` 与 FSAM/FCAM 结构；
   - 扩散调度可通过 `noise_scheduler`、`ddim_scheduler` 参数进行实验。
4. **多 GPU/分布式**

   - 目前使用 `torch.nn.DataParallel`，可升级为 DDP 以提升效率；记得调整 `gorilla` 日志与 checkpoint 保存逻辑。
5. **评估指标**

   - `utils/evaluation_utils` 提供多阈值组合 mAP，可依据新任务需求增删指标或修改 `synset_names`。

---

## 13. 已知限制与注意事项

- **深度质量依赖 LVM**：`TrainingDataset` 默认读取 DINOv2 深度，如未生成 `.npy` 则会抛错；需保证 tools 运行路径与数据路径匹配。
- **syn/real dataloader 长度需一致**：`zip()` 会在最短长度处停止，确保 `num_img_per_epoch * batch_size` 在两个域间匹配，否则真实或合成样本会被过早截断。
- **显存占用**：默认 batch（24+24）和超大 `num_workers` 需要 32G 以上显存；可在 YAML 中调低 `syn_bs`/`real_bs`。
- **对称处理依赖手工列表**：`sym_ids` 目前仅覆盖瓶/碗/罐/相机等，新增类别需设置对称标记，否则会导致训练/评估误差。
- **测试阶段依赖外部检测**：`TestDataset` 假设已经存在 Mask-RCNN 结果，若换用其它检测器需要同步修改数据加载逻辑。
- **世界增强模块**：`freeze_world_enhancer` 相关逻辑默认关闭，如需使用需提供匹配权重并确保 state_dict 前缀一致。

---

通过以上信息，可以快速定位任意功能模块，并在对其假设与依赖有清晰认识的前提下扩展或重构 MonoDiff9D。建议结合 `USAGE_GUIDE.md` 中的命令示例执行端到端流程，以验证环境与数据配置是否正确。完成关键修改后，务必运行 `test.py --only_eval` 复核指标，确保训练/推理逻辑保持一致。Feel free to iterate!
