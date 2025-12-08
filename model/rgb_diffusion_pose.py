import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from rotation_utils import Ortho6d2Mat
import torchvision
import torchvision.models as models
import matplotlib.pyplot as plt
from tools.visual_points import visual_points
from model.rgb_network import time_cond
from model.rgb_network import pose_s_mlp, pose_s_condition_FCAM1, pose_s_condition_FCAM2, pose_s_condition_FCAM3, pose_s_condition_FCAM4, pose_s_condition_FCAM5, pose_s_condition_FCAM6, pose_s_condition_FCAM7, pose_s_condition_concat0, pose_s_condition_concat1, pose_s_condition_concat2, pose_s_decoder
from model.rgb_network import pose_t_mlp, pose_t_condition_FCAM1, pose_t_condition_FCAM2, pose_t_condition_FCAM3, pose_t_condition_FCAM4, pose_t_condition_FCAM5, pose_t_condition_FCAM6, pose_t_condition_FCAM7, pose_t_condition_concat0, pose_t_condition_concat1, pose_t_condition_concat2, pose_t_decoder
from model.rgb_network import pose_R_mlp, pose_R_condition_FCAM1, pose_R_condition_FCAM2, pose_R_condition_FCAM3, pose_R_condition_FCAM4, pose_R_condition_FCAM5, pose_R_condition_FCAM6, pose_R_condition_FCAM7, pose_R_condition_concat0, pose_R_condition_concat1, pose_R_condition_concat2, pose_R_decoder
from model.rgb_network import rgb_FSAM, pts_to_rgb_FCAM1
from model.rgb_network import pts_FSAM, rgb_to_pts_FCAM1
from pointnet import PointNetfeat
from losses import SmoothL1Dis, ChamferDis, PoseDis
from diffusers import DDPMScheduler, DDIMScheduler
noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
ddim_scheduler = DDIMScheduler(num_train_timesteps=1000)
ddim_scheduler.set_timesteps(num_inference_steps=2)

REPO_ROOT = Path(__file__).resolve().parents[1]

def pose_guassian(b):
    noise_s = torch.randn(b, 3).cuda()
    noise_t = torch.randn(b, 3).cuda()
    noise_R = torch.randn(b, 3, 3).cuda()
    # noise_R = torch.randn(b, 6).cuda()
    # noise_R = Ortho6d2Mat(noise_R[:, :3].contiguous(), noise_R[:, 3:].contiguous()).view(-1,3,3) # bs*3*3
    return noise_s, noise_t, noise_R

def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """
    Converts rotation matrices to 6D rotation representation by Zhou et al.(http://aRiv.org/abs/1812.07035)
    by dropping the last row. Note that 6D representation is not unique.
    Args:
        matrix: batch of rotation matrices of size (*, 3, 3)
    Returns:
        6D rotation representation, of size (*, 6)
    """
    batch_dim = matrix.size()[:-2]
    return matrix[..., :2, :].clone().reshape(batch_dim + (6,))

def pose_forward_diffusion(delta_s, gt_s, delta_t, gt_t, delta_R, gt_R, diffusion_steps):

    diff_s = noise_scheduler.add_noise(gt_s, delta_s, diffusion_steps)  
    diff_t = noise_scheduler.add_noise(gt_t, delta_t, diffusion_steps)
    diff_R = noise_scheduler.add_noise(gt_R, delta_R, diffusion_steps)
    
    return diff_s, diff_t, diff_R

    
def _get_cfg_value(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_rgb_backbone(cfg):
    """
    Build RGB backbone according to config. Returns module and its output dim.
    """
    cfg = cfg or {}
    name = _get_cfg_value(cfg, "name", "resnet18")
    if name is None:
        name = "resnet18"
    name = str(name).lower()
    pretrained = _get_cfg_value(cfg, "pretrained", True)
    pretrained_path = _get_cfg_value(cfg, "pretrained_path", None)
    if isinstance(pretrained_path, str) and pretrained_path.strip() == "":
        pretrained_path = None

    if name == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif name.startswith("dinov2"):
        hub_repo = _get_cfg_value(cfg, "local_repo", "checkpoints/hub/facebookresearch_dinov2_main")
        if not os.path.isabs(hub_repo):
            hub_repo = str((REPO_ROOT / hub_repo).resolve())
        hub_model = _get_cfg_value(cfg, "hub_model", name)
        resize = _get_cfg_value(cfg, "image_size", 224)
        feature_key = _get_cfg_value(cfg, "feature_key", "x_norm_clstoken")
        freeze = _get_cfg_value(cfg, "freeze", True)
        dinov2_model = torch.hub.load(
            hub_repo,
            hub_model,
            source="local",
        )
        feat_dim = getattr(dinov2_model, "num_features", getattr(dinov2_model, "embed_dim", None))
        if feat_dim is None:
            raise ValueError(f"Unable to determine feature dimension for {hub_model}.")
        backbone = DINOv3FeatureExtractor(
            dinov2_model,
            resize_to=resize,
            feature_key=feature_key,
            keep_grad=not freeze,
        )
        pretrained_path = None
    elif name.startswith("dinov3"):
        hub_repo = _get_cfg_value(cfg, "local_repo", "checkpoints/hub/dinov3-main")
        if not os.path.isabs(hub_repo):
            hub_repo = str((REPO_ROOT / hub_repo).resolve())
        hub_model = _get_cfg_value(cfg, "hub_model", "dinov3_vitl16")
        weights_path = _get_cfg_value(cfg, "weights_path", "")
        resize = _get_cfg_value(cfg, "image_size", 224)
        feature_key = _get_cfg_value(cfg, "feature_key", "x_norm_clstoken")
        freeze = _get_cfg_value(cfg, "freeze", True)
        load_kwargs = {"source": "local"}
        if weights_path:
            load_kwargs["weights"] = weights_path
        dinov3_model = torch.hub.load(
            hub_repo,
            hub_model,
            **load_kwargs,
        )
        feat_dim = getattr(dinov3_model, "num_features", getattr(dinov3_model, "embed_dim", None))
        if feat_dim is None:
            raise ValueError(f"Unable to determine feature dimension for {hub_model}.")
        backbone = DINOv3FeatureExtractor(
            dinov3_model,
            resize_to=resize,
            feature_key=feature_key,
            keep_grad=not freeze,
        )
        pretrained_path = None
    else:
        raise ValueError(f"Unsupported rgb backbone: {name}")

    if pretrained_path is not None:
        state = torch.load(pretrained_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        backbone.load_state_dict(state, strict=False)

    return backbone, feat_dim, name


def _normalize_backbone_output(features):
    if isinstance(features, (list, tuple)):
        features = features[0]
    elif isinstance(features, dict):
        for key in ("features", "x", "logits"):
            if key in features:
                features = features[key]
                break
        else:
            # fall back to the first value
            features = next(iter(features.values()))
    return features


class DINOv3FeatureExtractor(nn.Module):
    """
    Adapter that wraps Meta's official DINOv3 hub models so they can replace the
    ResNet encoder without changing the downstream diffusion head.
    """

    def __init__(self, model, resize_to=224, feature_key="x_norm_clstoken", keep_grad=False):
        super().__init__()
        self.model = model
        self.resize_to = resize_to
        self.feature_key = feature_key
        self.keep_grad = keep_grad
        dataset_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        dataset_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("dataset_mean", dataset_mean, persistent=False)
        self.register_buffer("dataset_std", dataset_std, persistent=False)
        if not keep_grad:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

    def _resize(self, x):
        if self.resize_to is None:
            return x
        if isinstance(self.resize_to, (tuple, list)):
            target_size = tuple(self.resize_to)
        else:
            target_size = (self.resize_to, self.resize_to)
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bicubic", align_corners=False)
        return x

    def forward(self, x):
        x = x * self.dataset_std.to(x.device) + self.dataset_mean.to(x.device)
        x = torch.clamp(x, 0.0, 1.0)
        x = self._resize(x)
        if self.keep_grad:
            feats = self.model.forward_features(x)
        else:
            with torch.no_grad():
                feats = self.model.forward_features(x)
        if isinstance(feats, dict):
            if self.feature_key not in feats:
                raise KeyError(f"DINOv3 outputs do not contain key `{self.feature_key}`.")
            feats = feats[self.feature_key]
        return feats


class DIFFUSION(nn.Module):
    def __init__(self, text_condition_cfg=None, rgb_backbone_cfg=None):
        super(DIFFUSION, self).__init__()
        self.rgb_cam_extractor, rgb_dim, self.rgb_backbone_name = build_rgb_backbone(rgb_backbone_cfg)
        if rgb_dim != 512:
            self.rgb_feat_proj = nn.Sequential(
                nn.LayerNorm(rgb_dim),
                nn.Linear(rgb_dim, 512),
            )
        else:
            self.rgb_feat_proj = nn.Identity()
        self.pts_mlp = PointNetfeat()
        self.time_cond = time_cond() 
        self.rgb_FSAM = rgb_FSAM()
        self.pts_to_rgb1 = pts_to_rgb_FCAM1()

        self.pts_FSAM = pts_FSAM()
        self.rgb_to_pts1 = rgb_to_pts_FCAM1()

        self.pose_s_mlp = pose_s_mlp()
        self.denoise_s_net_FCAM1 = pose_s_condition_FCAM1()
        self.denoise_s_net_FCAM2 = pose_s_condition_FCAM2()
        self.denoise_s_net_FCAM3 = pose_s_condition_FCAM3()
        self.denoise_s_net_FCAM4 = pose_s_condition_FCAM4()
        self.denoise_s_net_FCAM5 = pose_s_condition_FCAM5()
        self.denoise_s_net_FCAM6 = pose_s_condition_FCAM6()
        self.denoise_s_net_FCAM7 = pose_s_condition_FCAM7()
        self.pose_s_condition_concat2 = pose_s_condition_concat2()
        self.pose_s_condition_concat1 = pose_s_condition_concat1()
        self.pose_s_condition_concat0 = pose_s_condition_concat0()
        self.pose_s_decoder = pose_s_decoder()
        
        self.pose_t_mlp = pose_t_mlp()
        self.denoise_t_net_FCAM1 = pose_t_condition_FCAM1()
        self.denoise_t_net_FCAM2 = pose_t_condition_FCAM2()
        self.denoise_t_net_FCAM3 = pose_t_condition_FCAM3()
        self.denoise_t_net_FCAM4 = pose_t_condition_FCAM4()
        self.denoise_t_net_FCAM5 = pose_t_condition_FCAM5()
        self.denoise_t_net_FCAM6 = pose_t_condition_FCAM6()
        self.denoise_t_net_FCAM7 = pose_t_condition_FCAM7()
        self.pose_t_condition_concat2 = pose_t_condition_concat2()
        self.pose_t_condition_concat1 = pose_t_condition_concat1()
        self.pose_t_condition_concat0 = pose_t_condition_concat0()
        self.pose_t_decoder = pose_t_decoder()
        
        self.pose_R_mlp = pose_R_mlp()
        self.denoise_R_net_FCAM1 = pose_R_condition_FCAM1()
        self.denoise_R_net_FCAM2 = pose_R_condition_FCAM2()
        self.denoise_R_net_FCAM3 = pose_R_condition_FCAM3()
        self.denoise_R_net_FCAM4 = pose_R_condition_FCAM4()
        self.denoise_R_net_FCAM5 = pose_R_condition_FCAM5()
        self.denoise_R_net_FCAM6 = pose_R_condition_FCAM6()
        self.denoise_R_net_FCAM7 = pose_R_condition_FCAM7()
        self.pose_R_condition_concat2 = pose_R_condition_concat2()
        self.pose_R_condition_concat1 = pose_R_condition_concat1()
        self.pose_R_condition_concat0 = pose_R_condition_concat0()
        self.pose_R_decoder = pose_R_decoder()

        self.max_step_size = 1000
        self.text_condition_cfg = text_condition_cfg
        self.use_text_condition = False
        self.text_embed_dim = None
        self.text_proj = None
        # self.text_to_rgb = None # Removed for concatenation
        # self.text_to_pts = None # Removed for concatenation
        self.cond_fusion = None # Added for feature fusion

        if text_condition_cfg is not None and _get_cfg_value(text_condition_cfg, "enable", False):
            self.use_text_condition = True
            self.text_embed_dim = _get_cfg_value(text_condition_cfg, "embedding_dim", 1024)
            self.text_proj = nn.Sequential(
                nn.LayerNorm(self.text_embed_dim),
                nn.Linear(self.text_embed_dim, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, 512),
            )
            # We will concatenate text features, so we need a fusion layer to bring dimensions back
            # Original dims: time(128) + rgb(512) + pts(512) = 1152 -> projected to 1408? 
            # Wait, line 340: condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1)
            # time_cond is 128 (line 338)
            # rgb_global is 512 (line 302/316)
            # pts_global is 512 (line 305/317)
            # Total = 1152. 
            # But the code comments say (B, 1408). 
            # Let's check if rgb_global or pts_global dimensions are different.
            # rgb_FSAM -> 512. pts_FSAM -> 512.
            # It seems the original code comment (1408) might be referring to an older version or I am missing something.
            # 128 + 512 + 512 = 1152. 
            # If we add text (512), it becomes 1152 + 512 = 1664.
            # We need to project it back to what the denoise net expects.
            # If denoise net expects 1408, then 1152 was padded? Or maybe 1408 is just wrong comment.
            # Let's assume the network expects 1408. 
            # Wait, I see `pose_s_condition_FCAM1`. Let's check `model/rgb_network.py` to be sure about input dim if possible.
            # For now, let's assume we need to maintain the dimension that `denoise_s_net_FCAM1` expects.
            # If the original code worked with `cat([time, rgb, pts])`, then the input dim is 1152.
            # The comment `# (B,1408)` might be misleading or from a version where rgb/pts were 640?
            # 640+640+128 = 1408. This suggests rgb/pts might be 640.
            # But `rgb_feat_proj` maps to 512.
            # Let's look at `rgb_network.py` if possible, but I can't right now.
            # I will assume the original concatenation was correct and just add a projection layer.
            
            # Let's default to projecting back to 1152 + 256? No, let's trust the code structure.
            # If we use concatenation, we should project [time, rgb, pts, text] back to [time, rgb, pts] dimension.
            # But wait, if I project, I lose the explicit separation. 
            # Ideally: cat([time, rgb, pts, text]) -> Linear -> 1408 (or whatever the net takes).
            # Since I don't know the exact expected dim (comment says 1408, calculation says 1152), 
            # I will implement a dynamic fusion that projects to `rgb_global.shape[-1] * 2 + time_cond.shape[-1]`.
            
            pass # logic moved to forward
            
            self.register_buffer("text_zero", torch.zeros(1, self.text_embed_dim))
        else:
            self.register_buffer("text_zero", torch.zeros(1, 1))

    def forward(self, inputs):
        end_points = {}
        rgb = inputs['rgb']
        pts = inputs['pts'] # b*1024*3
        b = rgb.size(0)
        rgb_feat = self.rgb_cam_extractor(rgb)
        rgb_feat = _normalize_backbone_output(rgb_feat)
        rgb_global = self.rgb_feat_proj(rgb_feat) # b*512
        c = torch.mean(pts, 1, keepdim=True)
        pts = pts - c
        pts_global = self.pts_mlp(pts.permute(0, 2, 1)) # b*512
        
        rgb_global0 = rgb_global.unsqueeze(1)   # (B,1,512)
        pts_global0 = pts_global.unsqueeze(1)   # (B,1,512)

        rgb_global1 = self.rgb_FSAM(rgb_global0) # b*512
        pts_global1 = self.pts_FSAM(pts_global0) # b*512

        rgb_global2 = self.pts_to_rgb1(pts_global1, rgb_global1) # b*512
        pts_global2 = self.rgb_to_pts1(rgb_global1, pts_global1) # b*512

        rgb_global = rgb_global2.squeeze(1)   # (B,512)
        pts_global = pts_global2.squeeze(1)   # (B,512)

        # Fixed CLIP Fusion: Use concatenation instead of addition
        text_feat = None
        if self.use_text_condition:
             text_feat = self._get_text_feat(inputs, rgb_global.device)

        del rgb_global0, rgb_global1, rgb_global2, pts_global0, pts_global1, pts_global2

        if self.training:
            gt_s = inputs['gt_s']
            gt_t = inputs['gt_t']
            gt_t = gt_t - c.squeeze(1)
            gt_R = inputs['gt_R']
            # gt_R = matrix_to_rotation_6d(gt_R)
            # gt_R = Ortho6d2Mat(gt_R[:, :3].contiguous(), gt_R[:, 3:].contiguous()).view(-1,3,3) # bs*3*3
            
            delta_s = torch.randn(b, 3).cuda()
            delta_t = torch.randn(b, 3).cuda()
            delta_R = torch.randn(b, 3, 3).cuda()
            # delta_R = torch.randn(b, 6).cuda()
            
            diffusion_steps = torch.randint(0, self.max_step_size, (b,), device='cuda').long() #[0, 999]
            time_cond = self.time_cond(diffusion_steps.float()) # b*128     
            diff_s, diff_t, diff_R = pose_forward_diffusion(delta_s, gt_s, delta_t, gt_t, delta_R, gt_R, diffusion_steps)
            
            # Original construction
            base_condition = torch.cat([time_cond, rgb_global, pts_global], dim=-1)
            
            if text_feat is not None:
                # If text is present, concatenate it.
                # NOTE: This changes the dimension of condition_emb_init!
                # The downstream FCAM layers must be able to handle this or we need to project back.
                # Since we want to fix the "addition" issue first without changing architecture definitions in other files (if they are hardcoded),
                # we must project back to the original dimension.
                # Original dim = 128 + 512 + 512 = 1152 (assuming comments about 1408 are old/incorrect or include something else).
                
                # However, to properly utilize text, we SHOULD expand the capacity.
                # But the user wants to "fix CLIP problem" first.
                # The safest fix that keeps semantic info separated is:
                # 1. Concat: [base, text]
                # 2. Project: Linear(base_dim + text_dim -> base_dim)
                # This forces the network to compress relevant text info into the existing channel space
                # without destructive interference like simple addition.
                
                if not hasattr(self, 'fusion_layer'):
                    # Lazy initialization of fusion layer on first forward to match dimensions
                    in_dim = base_condition.shape[-1] + text_feat.shape[-1]
                    out_dim = base_condition.shape[-1]
                    self.fusion_layer = nn.Sequential(
                        nn.Linear(in_dim, out_dim),
                        nn.ReLU(inplace=True)
                    ).to(base_condition.device)
                
                full_condition = torch.cat([base_condition, text_feat], dim=-1)
                condition_emb_init = self.fusion_layer(full_condition)
            else:
                condition_emb_init = base_condition

            # condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1)    # (B,1408)
            condition_emb_init = condition_emb_init.unsqueeze(1)   # (B,1,1408)

            pose_s_emb_init = self.pose_s_mlp(diff_s)

            pose_s_emb_1 = self.denoise_s_net_FCAM1(torch.cat([condition_emb_init, pose_s_emb_init], dim=-1)) # (B,1,1408)
            pose_s_emb_2 = self.denoise_s_net_FCAM2(pose_s_emb_1)
            pose_s_emb_3 = self.denoise_s_net_FCAM3(pose_s_emb_2)
            pose_s_emb_4 = self.denoise_s_net_FCAM4(pose_s_emb_3)
            pose_s_34 = self.pose_s_condition_concat2(pose_s_emb_3, pose_s_emb_4)
            pose_s_emb_5 = self.denoise_s_net_FCAM5(pose_s_34)
            pose_s_25 = self.pose_s_condition_concat1(pose_s_emb_2, pose_s_emb_5)
            pose_s_emb_6 = self.denoise_s_net_FCAM6(pose_s_25) 
            pose_s_16 = self.pose_s_condition_concat0(pose_s_emb_1, pose_s_emb_6)
            pose_s_emb_7 = self.denoise_s_net_FCAM7(pose_s_16) 
            pred_delta_s = self.pose_s_decoder(pose_s_emb_7)

            pose_t_emb_init = self.pose_t_mlp(diff_t)

            pose_t_emb_1 = self.denoise_t_net_FCAM1(torch.cat([condition_emb_init, pose_t_emb_init], dim=-1)) # (B,1,1408)
            pose_t_emb_2 = self.denoise_t_net_FCAM2(pose_t_emb_1)
            pose_t_emb_3 = self.denoise_t_net_FCAM3(pose_t_emb_2)
            pose_t_emb_4 = self.denoise_t_net_FCAM4(pose_t_emb_3)
            pose_t_34 = self.pose_t_condition_concat2(pose_t_emb_3, pose_t_emb_4)
            pose_t_emb_5 = self.denoise_t_net_FCAM5(pose_t_34)
            pose_t_25 = self.pose_t_condition_concat1(pose_t_emb_2, pose_t_emb_5)
            pose_t_emb_6 = self.denoise_t_net_FCAM6(pose_t_25) 
            pose_t_16 = self.pose_t_condition_concat0(pose_t_emb_1, pose_t_emb_6)
            pose_t_emb_7 = self.denoise_t_net_FCAM7(pose_t_16) 
            pred_delta_t = self.pose_t_decoder(pose_t_emb_7)

            pose_R_emb_init = self.pose_R_mlp(diff_R.reshape(b, 9))
            # pose_R_emb_init = self.pose_R_mlp(diff_R) # bs*6
            
            pose_R_emb_1 = self.denoise_R_net_FCAM1(torch.cat([condition_emb_init, pose_R_emb_init], dim=-1)) # (B,1,1408)
            pose_R_emb_2 = self.denoise_R_net_FCAM2(pose_R_emb_1)
            pose_R_emb_3 = self.denoise_R_net_FCAM3(pose_R_emb_2)
            pose_R_emb_4 = self.denoise_R_net_FCAM4(pose_R_emb_3)
            pose_R_34 = self.pose_R_condition_concat2(pose_R_emb_3, pose_R_emb_4)
            pose_R_emb_5 = self.denoise_R_net_FCAM5(pose_R_34)
            pose_R_25 = self.pose_R_condition_concat1(pose_R_emb_2, pose_R_emb_5)
            pose_R_emb_6 = self.denoise_R_net_FCAM6(pose_R_25) 
            pose_R_16 = self.pose_R_condition_concat0(pose_R_emb_1, pose_R_emb_6)
            pose_R_emb_7 = self.denoise_R_net_FCAM7(pose_R_16) 
            pred_delta_R = self.pose_R_decoder(pose_R_emb_7)

            pred_delta_R = pred_delta_R.reshape(b, 3, 3)

            end_points['pred_size1'] = pred_delta_s
            end_points['pred_translation1'] = pred_delta_t
            end_points['pred_rotation1'] = pred_delta_R

            end_points['delta_size0'] = delta_s
            end_points['delta_translation0'] = delta_t
            end_points['delta_rotation0'] = delta_R
        else:
            sample_s, sample_t, sample_R = pose_guassian(b)
            
            # Prepare text feat once for inference
            text_feat = None
            if self.use_text_condition:
                 text_feat = self._get_text_feat(inputs, rgb_global.device)

            for i, t in enumerate(ddim_scheduler.timesteps): # 500, 0
            # for i, t in enumerate(noise_scheduler.timesteps):
                # if t < 400: #1000, 400, no
                #     continue
                # print(t)
                time_cond = torch.full((b,), t, dtype=torch.float).cuda() #.cuda()
                # Get model pred
                with torch.no_grad():
                    time_cond = self.time_cond(time_cond)
                    
                    base_condition = torch.cat([time_cond, rgb_global, pts_global], dim=-1)
                    if text_feat is not None:
                         if not hasattr(self, 'fusion_layer'):
                            # Should be initialized from loading weights if trained, 
                            # but for safety in first run or testing untrained logic
                            in_dim = base_condition.shape[-1] + text_feat.shape[-1]
                            out_dim = base_condition.shape[-1]
                            self.fusion_layer = nn.Sequential(
                                nn.Linear(in_dim, out_dim),
                                nn.ReLU(inplace=True)
                            ).to(base_condition.device)
                         
                         full_condition = torch.cat([base_condition, text_feat], dim=-1)
                         condition_emb_init = self.fusion_layer(full_condition)
                    else:
                         condition_emb_init = base_condition
                    
                    # condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1)    # (B,1408)
                    condition_emb_init = condition_emb_init.unsqueeze(1)   # (B,1,1408)

                    pose_s_emb_init = self.pose_s_mlp(sample_s)
                    
                    pose_s_emb_1 = self.denoise_s_net_FCAM1(torch.cat([condition_emb_init, pose_s_emb_init], dim=-1)) # (B,1,1408)
                    pose_s_emb_2 = self.denoise_s_net_FCAM2(pose_s_emb_1)
                    pose_s_emb_3 = self.denoise_s_net_FCAM3(pose_s_emb_2)
                    pose_s_emb_4 = self.denoise_s_net_FCAM4(pose_s_emb_3)
                    pose_s_34 = self.pose_s_condition_concat2(pose_s_emb_3, pose_s_emb_4)
                    pose_s_emb_5 = self.denoise_s_net_FCAM5(pose_s_34)
                    pose_s_25 = self.pose_s_condition_concat1(pose_s_emb_2, pose_s_emb_5)
                    pose_s_emb_6 = self.denoise_s_net_FCAM6(pose_s_25) 
                    pose_s_16 = self.pose_s_condition_concat0(pose_s_emb_1, pose_s_emb_6)
                    pose_s_emb_7 = self.denoise_s_net_FCAM7(pose_s_16) 
                    pred_delta_s = self.pose_s_decoder(pose_s_emb_7)

                    pose_t_emb_init = self.pose_t_mlp(sample_t)

                    pose_t_emb_1 = self.denoise_t_net_FCAM1(torch.cat([condition_emb_init, pose_t_emb_init], dim=-1)) # (B,1,1408)
                    pose_t_emb_2 = self.denoise_t_net_FCAM2(pose_t_emb_1)
                    pose_t_emb_3 = self.denoise_t_net_FCAM3(pose_t_emb_2)
                    pose_t_emb_4 = self.denoise_t_net_FCAM4(pose_t_emb_3)
                    pose_t_34 = self.pose_t_condition_concat2(pose_t_emb_3, pose_t_emb_4)
                    pose_t_emb_5 = self.denoise_t_net_FCAM5(pose_t_34)
                    pose_t_25 = self.pose_t_condition_concat1(pose_t_emb_2, pose_t_emb_5)
                    pose_t_emb_6 = self.denoise_t_net_FCAM6(pose_t_25) 
                    pose_t_16 = self.pose_t_condition_concat0(pose_t_emb_1, pose_t_emb_6)
                    pose_t_emb_7 = self.denoise_t_net_FCAM7(pose_t_16) 
                    pred_delta_t = self.pose_t_decoder(pose_t_emb_7)

                    pose_R_emb_init = self.pose_R_mlp(sample_R.reshape(b, 9))
                    # pose_R_emb_init = self.pose_R_mlp(diff_R) # bs*6
                    
                    pose_R_emb_1 = self.denoise_R_net_FCAM1(torch.cat([condition_emb_init, pose_R_emb_init], dim=-1)) # (B,1,1408)
                    pose_R_emb_2 = self.denoise_R_net_FCAM2(pose_R_emb_1)
                    pose_R_emb_3 = self.denoise_R_net_FCAM3(pose_R_emb_2)
                    pose_R_emb_4 = self.denoise_R_net_FCAM4(pose_R_emb_3)
                    pose_R_34 = self.pose_R_condition_concat2(pose_R_emb_3, pose_R_emb_4)
                    pose_R_emb_5 = self.denoise_R_net_FCAM5(pose_R_34)
                    pose_R_25 = self.pose_R_condition_concat1(pose_R_emb_2, pose_R_emb_5)
                    pose_R_emb_6 = self.denoise_R_net_FCAM6(pose_R_25) 
                    pose_R_16 = self.pose_R_condition_concat0(pose_R_emb_1, pose_R_emb_6)
                    pose_R_emb_7 = self.denoise_R_net_FCAM7(pose_R_16) 
                    pred_delta_R = self.pose_R_decoder(pose_R_emb_7)
                    pred_delta_R =  pred_delta_R.reshape(b, 3, 3)

                # Update sample with step
                # sample_s = noise_scheduler.step(pred_delta_s, t, sample_s).prev_sample
                # sample_t = noise_scheduler.step(pred_delta_t, t, sample_t).prev_sample
                # sample_R = noise_scheduler.step(pred_delta_R, t, sample_R).prev_sample
                sample_s = ddim_scheduler.step(pred_delta_s, t, sample_s).prev_sample
                sample_t = ddim_scheduler.step(pred_delta_t, t, sample_t).prev_sample
                sample_R = ddim_scheduler.step(pred_delta_R, t, sample_R).prev_sample
            
            end_points['pred_size'] = sample_s
            end_points['pred_translation'] = sample_t+c.squeeze(1)
            # end_points['pred_translation'] = sample_t
            end_points['pred_rotation'] = sample_R
            # end_points['pred_rotation'] = Ortho6d2Mat(sample_R[:, :3].contiguous(), sample_R[:, 3:].contiguous()).view(-1,3,3) # bs*3*3

        return end_points

    def _get_text_feat(self, inputs, device):
        text_emb = inputs.get('text_emb', None)
        if text_emb is None:
            text_emb = self.text_zero
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        text_emb = text_emb.to(device).float()
        # Match batch size
        # Note: In inference or some training loops, rgb_global size might differ if batches are split, 
        # but usually they match. Here we trust the caller handles batch alignment or broadcasting.
        # But strictly, we should align with `b` from forward. 
        # The original code expanded it.
        # Let's check shape against text_emb's own batch dim vs expected.
        # We can't easily check `b` here without passing it, but expand is safe if text_emb is 1.
        if text_emb.shape[0] == 1 and inputs['rgb'].shape[0] > 1:
             text_emb = text_emb.expand(inputs['rgb'].shape[0], -1)
             
        text_feat = self.text_proj(text_emb)
        return text_feat


class SupervisedLoss(nn.Module):
    def __init__(self, cfg):
        super(SupervisedLoss, self).__init__()
        self.cfg=cfg.loss

    def forward(self, end_points):

        s1 = end_points['pred_size1']
        t1 = end_points['pred_translation1']
        R1 = end_points['pred_rotation1']

        s = end_points['delta_size0']
        t = end_points['delta_translation0']
        R = end_points['delta_rotation0']

        loss_pose = self._get_loss(s1, t1, R1, s, t, R)
        return loss_pose
    
    def _get_loss(self, s0, t0, R0, s1, t1, R1):
        loss_pose = PoseDis(s0, t0, R0, s1, t1, R1)
        return loss_pose
    
    def _get_loss_shape(self, shape_pred, shape_truth):
        loss_shape = ChamferDis(shape_pred, shape_truth)
        return loss_shape
    
    def _get_loss_nocs_shape(self, nocs_shape_pred, nocs_shape_truth):
        loss_nocs_shape = SmoothL1Dis(nocs_shape_pred, nocs_shape_truth)
        return loss_nocs_shape
 
