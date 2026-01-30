import os
import math
import cv2
import glob
import numpy as np
import _pickle as cPickle
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from data_augmentation import data_augment, get_rotation
from test_augmentation import TestAugmentation, create_test_augmentation
import copy
# import open3d as o3d
from data_utils import load_depth, load_composed_depth, get_bbox, fill_missing, get_bbox_from_mask

from common_utils import write_obj
from utils.text_prompt import create_prompt_bank, _cfg_get

CANONICAL_CATEGORIES = ['bottle', 'bowl', 'camera', 'can', 'laptop', 'mug']

# 类别名称到ID的映射 (1-indexed)
CATEGORY_NAME_TO_ID = {'bottle': 1, 'bowl': 2, 'camera': 3, 'can': 4, 'laptop': 5, 'mug': 6}
# ID到类别名称的映射 (1-indexed)
ID_TO_CATEGORY_NAME = {1: 'bottle', 2: 'bowl', 3: 'camera', 4: 'can', 5: 'laptop', 6: 'mug'}


def parse_category_filter(exclude_categories=None, include_categories=None):
    """
    解析类别过滤配置，返回有效的类别ID集合
    
    Args:
        exclude_categories: 要排除的类别列表 (用于训练时的LOO)
        include_categories: 要包含的类别列表 (用于测试时只测特定类别)
        
    Returns:
        valid_cat_ids: 有效类别ID的集合 (1-indexed)，None表示不过滤
    """
    if exclude_categories and include_categories:
        raise ValueError("不能同时指定 exclude_categories 和 include_categories")
    
    if exclude_categories:
        # 排除指定类别
        if isinstance(exclude_categories, str):
            exclude_categories = [exclude_categories]
        exclude_ids = set()
        for cat in exclude_categories:
            if cat in CATEGORY_NAME_TO_ID:
                exclude_ids.add(CATEGORY_NAME_TO_ID[cat])
            else:
                print(f"[Warning] Unknown category to exclude: {cat}")
        valid_cat_ids = set(CATEGORY_NAME_TO_ID.values()) - exclude_ids
        return valid_cat_ids if valid_cat_ids else None
    
    if include_categories:
        # 只包含指定类别
        if isinstance(include_categories, str):
            include_categories = [include_categories]
        valid_cat_ids = set()
        for cat in include_categories:
            if cat in CATEGORY_NAME_TO_ID:
                valid_cat_ids.add(CATEGORY_NAME_TO_ID[cat])
            else:
                print(f"[Warning] Unknown category to include: {cat}")
        return valid_cat_ids if valid_cat_ids else None
    
    return None  # 不过滤


DEPTH_SUFFIX_MAP = {
    "dinov2": "_dinov2_depth.npy",
    "dinov2_large": "_dinov2_large_depth.npy",
    "metric3d": "_metric3d_depth.npy",
    "da3": "_da3_metric_depth.npy",  # DA3METRIC-LARGE depth
}


def _depth_suffix_candidates(depth_type, prefer_large=False):
    """
    Get depth file suffix candidates for loading.
    
    Args:
        depth_type: Primary depth type (dinov2, dinov2_large, metric3d, da3)
        prefer_large: If True, prefer larger/better models
        
    Returns:
        List of suffix candidates to try in order
    """
    suffixes = []
    primary = DEPTH_SUFFIX_MAP.get(depth_type)
    if primary:
        suffixes.append(primary)
    
    # For metric depth models, try DA3 as high-quality fallback
    if prefer_large and depth_type in ("da3", "metric3d"):
        if "_da3_metric_depth.npy" not in suffixes:
            suffixes.append("_da3_metric_depth.npy")
        if "_metric3d_depth.npy" not in suffixes:
            suffixes.append("_metric3d_depth.npy")
    
    # For relative depth models, fallback to dinov2 variants
    if prefer_large:
        if "_dinov2_large_depth.npy" not in suffixes:
            suffixes.append("_dinov2_large_depth.npy")
        if "_dinov2_depth.npy" not in suffixes:
            suffixes.append("_dinov2_depth.npy")
    
    # Final fallback: try dinov2 variants (most commonly available)
    for fallback in ("_dinov2_depth.npy", "_dinov2_large_depth.npy"):
        if fallback not in suffixes:
            suffixes.append(fallback)
    
    return suffixes


def load_depth_with_fallback(base_path, depth_type="dinov2", prefer_large=False):
    for suffix in _depth_suffix_candidates(depth_type, prefer_large=prefer_large):
        candidate = base_path + suffix
        if os.path.exists(candidate):
            return np.load(candidate)
    raise FileNotFoundError(
        f"Depth file not found for base path {base_path}. Checked suffixes: "
        f"{_depth_suffix_candidates(depth_type, prefer_large)}"
    )


def _prepare_depth_array(depth):
    depth = np.asarray(depth)
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Depth array must be 2D after squeeze; got shape {depth.shape}")
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    if depth.dtype != np.float32:
        depth = depth.astype(np.float32, copy=False)
    if not depth.flags.c_contiguous:
        depth = np.ascontiguousarray(depth)
    return depth


class TrainingDataset(Dataset):
    def __init__(self, config, data_dir, data_type='real', num_img_per_epoch=-1,
                 use_fill_miss=True, use_composed_img=True, per_obj='', text_cfg=None,
                 exclude_categories=None):
        """
        训练数据集
        
        Args:
            config: 训练配置
            data_dir: 数据目录
            data_type: 数据类型 ('syn' 或 'real_withLabel')
            num_img_per_epoch: 每个epoch的图像数量
            use_fill_miss: 是否填充缺失深度
            use_composed_img: 是否使用合成图像
            per_obj: 按单个物体过滤 (旧方式，保持兼容)
            text_cfg: 文本条件配置
            exclude_categories: 要排除的类别列表 (用于LOO训练)，如 ['mug'] 或 'mug'
        """
        self.config = config
        self.data_dir = data_dir
        self.data_type = data_type
        self.use_shape_aug = config.get("use_shape_aug", False)
        self.num_img_per_epoch = num_img_per_epoch

        self.use_fill_miss = use_fill_miss
        self.use_composed_img = use_composed_img

        self.img_size = self.config.img_size
        self.sample_num = self.config.sample_num
        self.depth_type = self.config.get("depth_type", "dinov2")
        
        # LOO类别过滤
        self.exclude_categories = exclude_categories
        self.valid_cat_ids = parse_category_filter(exclude_categories=exclude_categories)
        if self.valid_cat_ids is not None:
            print(f"[TrainingDataset] LOO mode: excluding {exclude_categories}, "
                  f"training on categories: {[ID_TO_CATEGORY_NAME[i] for i in sorted(self.valid_cat_ids)]}")

        if data_type == 'syn':
            img_path = 'CAMERA/train_list.txt'
            model_path = 'obj_models/camera_train.pkl'
            self.intrinsics = [577.5, 577.5, 319.5, 239.5]
        elif data_type == 'real_withLabel':
            img_path = 'Real/train_list.txt'
            model_path = 'obj_models/real_train.pkl'
            self.intrinsics = [591.0125, 590.16775, 322.525, 244.11084]
        else:
            assert False, 'wrong data type of {} in data loader !'.format(data_type)

        img_list = [os.path.join(img_path.split('/')[0], line.rstrip('\n'))
                        for line in open(os.path.join(self.data_dir, img_path))]
        self.cat_names = list(CANONICAL_CATEGORIES)
        self.cat_name2id = CATEGORY_NAME_TO_ID.copy()
        self.id2cat_name_CAMERA = {'1': '02876657',
                                   '2': '02880940',
                                   '3': '02942699',
                                   '4': '02946921',
                                   '5': '03642806',
                                   '6': '03797390'}
        if data_type == "syn":
            self.id2cat_name = self.id2cat_name_CAMERA
        else:
            self.id2cat_name = {'1': 'bottle', '2': 'bowl', '3': 'camera', '4': 'can', '5': 'laptop', '6': 'mug'}
        self.per_obj = per_obj
        self.per_obj_id = None
        if self.per_obj in self.cat_names:
            self.per_obj_id = self.cat_name2id[self.per_obj]
            img_list_cache_dir = os.path.join(self.data_dir, 'img_list')
            if not os.path.exists(img_list_cache_dir):
                os.makedirs(img_list_cache_dir)
            img_list_cache_filename = os.path.join(img_list_cache_dir, f'{per_obj}_{data_type}_img_list.txt')
            if os.path.exists(img_list_cache_filename):
                print(f'read image list cache from {img_list_cache_filename}')
                img_list_obj = [line.rstrip('\n') for line in open(os.path.join(data_dir, img_list_cache_filename))]
            else:
                # needs to reorganize img_list
                s_obj_id = self.cat_name2id[self.per_obj]
                img_list_obj = []
                from tqdm import tqdm
                for i in tqdm(range(len(img_list))):
                    gt_path = os.path.join(self.data_dir, img_list[i] + '_label.pkl')
                    try:
                        with open(gt_path, 'rb') as f:
                            gts = cPickle.load(f)
                        id_list = gts['class_ids']
                        if s_obj_id in id_list:
                            img_list_obj.append(img_list[i])
                    except:
                        print(f'WARNING {gt_path} is empty')
                        continue
                with open(img_list_cache_filename, 'w') as f:
                    for img_path in img_list_obj:
                        f.write("%s\n" % img_path)
                print(f'save image list cache to {img_list_cache_filename}')
            img_list = img_list_obj

        self.img_list = img_list
        self.img_index = np.arange(len(self.img_list))


        self.models = {}
        with open(os.path.join(self.data_dir, model_path), 'rb') as f:
            self.models.update(cPickle.load(f))

        self.xmap = np.array([[i for i in range(640)] for j in range(480)])
        self.ymap = np.array([[j for i in range(640)] for j in range(480)])
        self.sym_ids = [0, 1, 3]    # 0-indexed
        self.norm_scale = 1000.0    # normalization scale
        self.colorjitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.transform = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                  std=[0.229, 0.224, 0.225])])

        print('{} images found.'.format(len(self.img_list)))
        print('{} models loaded.'.format(len(self.models)))

        self.text_cfg = text_cfg
        self.text_prompt_bank = None
        self.text_dropout_prob = 0.0
        self._init_text_prompts(apply_dropout=True)

    def _init_text_prompts(self, apply_dropout):
        if self.text_cfg is None:
            return
        try:
            prompt_bank = create_prompt_bank(self.cat_names, self.text_cfg, base_dir=self.data_dir)
        except (ImportError, FileNotFoundError) as exc:
            print(f"[TextPrompt] {exc}")
            prompt_bank = None
        self.text_prompt_bank = prompt_bank
        if prompt_bank is not None:
            dropout_prob = _cfg_get(self.text_cfg, "dropout_prob", 0.0) if apply_dropout else 0.0
            self.text_dropout_prob = dropout_prob
        else:
            self.text_dropout_prob = 0.0

    def __len__(self):
        if self.num_img_per_epoch == -1:
            return len(self.img_list)
        else:
            return self.num_img_per_epoch

    def reset(self):
        assert self.num_img_per_epoch != -1
        num_img = len(self.img_list)
        if num_img <= self.num_img_per_epoch:
            self.img_index = np.random.choice(num_img, self.num_img_per_epoch)
        else:
            self.img_index = np.random.choice(num_img, self.num_img_per_epoch, replace=False)

    def generate_aug_parameters(self, s_x=(0.8, 1.2), s_y=(0.8, 1.2), s_z=(0.8, 1.2), ax=50, ay=50, az=50, a=15):
        # for bb aug
        ex, ey, ez = np.random.rand(3)
        ex = ex * (s_x[1] - s_x[0]) + s_x[0] # 随机拉伸 bb
        ey = ey * (s_y[1] - s_y[0]) + s_y[0]
        ez = ez * (s_z[1] - s_z[0]) + s_z[0]
        # for R, t aug
        Rm = get_rotation(np.random.uniform(-a, a), np.random.uniform(-a, a), np.random.uniform(-a, a)) # 获得随机的旋转，在每个角度随机旋转-15，15度
        dx = np.random.rand() * 2 * ax - ax # translation aug
        dy = np.random.rand() * 2 * ay - ay # translation aug
        dz = np.random.rand() * 2 * az - az # translation aug
        return np.array([ex, ey, ez], dtype=np.float32), np.array([dx, dy, dz], dtype=np.float32) / 1000.0, Rm

    def get_sym_info(self, c, mug_handle=1):
        #  sym_info  c0 : face classfication  c1, c2, c3:Three view symmetry, correspond to xy, xz, yz respectively
        # c0: 0 no symmetry 1 axis symmetry 2 two reflection planes 3 unimplemented type
        #  Y axis points upwards, x axis pass through the handle, z axis otherwise
        #
        # for specific defination, see sketch_loss
        if c == 'bottle':
            sym = np.array([1, 1, 0, 1], dtype=np.int_)
        elif c == 'bowl':
            sym = np.array([1, 1, 0, 1], dtype=np.int_)
        elif c == 'camera':
            sym = np.array([0, 0, 0, 0], dtype=np.int_)
        elif c == 'can':
            sym = np.array([1, 1, 1, 1], dtype=np.int_)
        elif c == 'laptop':
            sym = np.array([0, 1, 0, 0], dtype=np.int_)
        elif c == 'mug' and mug_handle == 1:
            sym = np.array([0, 1, 0, 0], dtype=np.int_)  # for mug, we currently mark it as no symmetry
        elif c == 'mug' and mug_handle == 0:
            sym = np.array([1, 0, 0, 0], dtype=np.int_)
        else:
            sym = np.array([0, 0, 0, 0], dtype=np.int_)
        return sym


    def __getitem__(self, index):
        img_path = os.path.join(self.data_dir, self.img_list[self.img_index[index]])
        if self.data_type == 'syn' and self.use_composed_img:
            # print("img_path:", img_path)
            depth = load_composed_depth(img_path) #flase
        else:
            depth = load_depth_with_fallback(img_path, self.depth_type)
            depth = _prepare_depth_array(depth)
        if depth is None:
            index = np.random.randint(self.__len__())
            return self.__getitem__(index)
        if self.use_fill_miss:
            # depth = fill_missing(depth, self.norm_scale, 1) #Ture
            depth = fill_missing(depth, 1, 1) #Ture

        # mask
        with open(img_path + '_label.pkl', 'rb') as f:
            gts = cPickle.load(f)
        num_instance = len(gts['instance_ids'])
        assert(len(gts['class_ids'])==len(gts['instance_ids']))
        mask = cv2.imread(img_path + '_mask.png')[:, :, 2] #480*640

        if self.per_obj != '':
            idx = gts['class_ids'].index(self.per_obj_id)
        else:
            # LOO过滤：只选择有效类别的实例
            if self.valid_cat_ids is not None:
                valid_indices = [i for i, cid in enumerate(gts['class_ids']) if cid in self.valid_cat_ids]
                if len(valid_indices) == 0:
                    # 该图像没有有效类别的实例，随机选择另一张图像
                    index = np.random.randint(self.__len__())
                    return self.__getitem__(index)
                idx = valid_indices[np.random.randint(0, len(valid_indices))]
            else:
                idx = np.random.randint(0, num_instance)
        cat_id = gts['class_ids'][idx] - 1 # convert to 0-indexed
        rmin, rmax, cmin, cmax = get_bbox(gts['bboxes'][idx])
        mask = np.equal(mask, gts['instance_ids'][idx])             

        mask = np.logical_and(mask , depth > 0)

        # choose
        choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
        if len(choose)<=0:
            index = np.random.randint(self.__len__())
            return self.__getitem__(index)
        if len(choose) <= self.sample_num:
            choose_idx = np.random.choice(len(choose), self.sample_num)
        else:
            choose_idx = np.random.choice(len(choose), self.sample_num, replace=False)
        choose = choose[choose_idx]

        # pts
        cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics
        # pts2 = depth.copy() / self.norm_scale
        pts2 = depth.copy()
        pts0 = (self.xmap - cam_cx) * pts2 / cam_fx
        pts1 = (self.ymap - cam_cy) * pts2 / cam_fy
        pts = np.transpose(np.stack([pts0, pts1, pts2]), (1,2,0)).astype(np.float32) # 480*640*3
        pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :]
        pts = pts + np.clip(0.001*np.random.randn(pts.shape[0], 3), -0.005, 0.005)      

        # rgb
        rgb = cv2.imread(img_path + '_color.png')[:, :, :3]
        rgb = rgb[:, :, ::-1] # 480*640*3


        mask1 = mask[rmin:rmax, cmin:cmax] #!!!!
        mask1 = np.repeat(mask1[:, :, np.newaxis], 3, axis=2)
        rgb = rgb[rmin:rmax, cmin:cmax, :].copy() * mask1.astype(int)
        rgb = rgb.astype(np.uint8)

        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        rgb = self.colorjitter(Image.fromarray(np.uint8(rgb)))
        rgb = self.transform(np.array(rgb))

        # update choose
        crop_w = rmax - rmin
        ratio = self.img_size / crop_w
        col_idx = choose % crop_w
        row_idx = choose // crop_w
        choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)

        ret_dict = {}
        ret_dict['pts'] = torch.FloatTensor(pts) # N*3
        ret_dict['rgb'] = torch.FloatTensor(rgb)
        ret_dict['choose'] = torch.IntTensor(choose).long()
        ret_dict['category_label'] = torch.IntTensor([cat_id]).long()
        if self.text_prompt_bank is not None:
            text_emb = self.text_prompt_bank.get(self.cat_names[cat_id]).clone()
            if self.text_dropout_prob > 0 and np.random.rand() < self.text_dropout_prob:
                text_emb = self.text_prompt_bank.dropout_embedding().clone()
            ret_dict['text_emb'] = text_emb.float()

        if self.data_type == 'syn' or self.data_type == 'real_withLabel':
            model = self.models[gts['model_list'][idx]].astype(np.float32)
            translation = gts['translations'][idx].astype(np.float32)
            rotation = gts['rotations'][idx].astype(np.float32)
            size = gts['scales'][idx] * gts['sizes'][idx].astype(np.float32)

            if cat_id in self.sym_ids:
                theta_x = rotation[0, 0] + rotation[2, 2]
                theta_y = rotation[0, 2] - rotation[2, 0]
                r_norm = math.sqrt(theta_x**2 + theta_y**2)
                s_map = np.array([[theta_x/r_norm, 0.0, -theta_y/r_norm],
                                    [0.0,            1.0,  0.0           ],
                                    [theta_y/r_norm, 0.0,  theta_x/r_norm]])
                rotation = rotation @ s_map
            qo = (pts - translation[np.newaxis, :]) / (np.linalg.norm(size)+1e-8) @ rotation

            sRT = np.identity(4, dtype=np.float32)
            sRT[:3, :3] = gts['scales'][idx] * rotation
            sRT[:3, 3] = translation


            ret_dict['model'] = torch.FloatTensor(model)
            ret_dict['qo'] = torch.FloatTensor(qo)
            ret_dict['translation_label'] = torch.FloatTensor(translation)
            
            ret_dict['rotation_label'] = torch.FloatTensor(rotation)
            ret_dict['size_label'] = torch.FloatTensor(size)
            sym_info = self.get_sym_info(self.id2cat_name[str(cat_id + 1)], mug_handle=1)
            ret_dict['sym_info'] =  torch.IntTensor(sym_info).long()
            # generate augmentation parameters
            if self.use_shape_aug:
                bb_aug, rt_aug_t, rt_aug_R = self.generate_aug_parameters()
                # if cat_id == 5 and self.data_type == 'real_withLabel':
                #     mug_handle = 
                # else:
                #     mug_handle = 1

                # sym_info = self.get_sym_info(self.id2cat_name[str(cat_id + 1)], mug_handle=1)

                aug_bb = torch.as_tensor(bb_aug, dtype=torch.float32).contiguous()
                aug_rt_t = torch.as_tensor(rt_aug_t, dtype=torch.float32).contiguous()
                aug_rt_r = torch.as_tensor(rt_aug_R, dtype=torch.float32).contiguous() 

                PC_da, gt_R_da, gt_t_da, gt_s_da, model_point, PC_nocs = data_augment(self.config, ret_dict['pts'], ret_dict['rotation_label'],
                                                                                        ret_dict['translation_label'], ret_dict['size_label'], sym_info,
                                                                                        aug_bb, aug_rt_t, aug_rt_r, ret_dict['model'], gts['scales'][idx], ret_dict['qo'],
                                                                                        ret_dict['category_label'])
                
                sRT = np.identity(4, dtype=np.float32)
                sRT[:3, :3] = torch.norm(gt_s_da) * gt_R_da
                sRT[:3, 3] = gt_t_da

                ret_dict['pts'] = PC_da
                ret_dict['rotation_label'] = gt_R_da
                ret_dict['translation_label'] = gt_t_da
                ret_dict['size_label'] = gt_s_da
                ret_dict['model'] = model_point
                ret_dict['qo'] = PC_nocs

        return ret_dict


class TestDataset():
    def __init__(self, config, data_dir, text_cfg=None, visual_constraint_cfg=None, test_categories=None):
        """
        测试数据集
        
        Args:
            config: 测试配置
            data_dir: 数据目录
            text_cfg: 文本条件配置
            visual_constraint_cfg: 视觉受限场景配置，支持以下格式：
                - None: 不启用视觉受限测试
                - str: 预设场景名称 ('low_light_mild', 'occlusion_moderate' 等)
                - dict: 完整配置字典，包含 'low_light' 和/或 'occlusion' 配置
            test_categories: 只测试的类别列表 (用于LOO测试)，如 ['mug'] 或 'mug'
                - None: 测试所有类别
                - list/str: 只测试指定类别 (通常是训练时排除的类别)
        """
        self.data_dir = data_dir
        model_path = 'obj_models/real_test.pkl'

        self.img_size = config.img_size
        self.sample_num = config.sample_num
        self.intrinsics = [591.0125, 590.16775, 322.525, 244.11084]
        
        # LOO类别过滤
        self.test_categories = test_categories
        self.valid_cat_ids = parse_category_filter(include_categories=test_categories)
        if self.valid_cat_ids is not None:
            print(f"[TestDataset] LOO mode: only testing categories: {[ID_TO_CATEGORY_NAME[i] for i in sorted(self.valid_cat_ids)]}")

        result_pkl_list = glob.glob(os.path.join(self.data_dir, 'data', 'segmentation_results', 'test_trainedwithMask', 'results_*.pkl'))
        # result_pkl_list = glob.glob(os.path.join(self.data_dir, 'data', 'mrcnn_results', 'real_test', 'results_*.pkl'))
        self.result_pkl_list = sorted(result_pkl_list)
        n_image = len(result_pkl_list)
        print('no. of test images: {}\n'.format(n_image))

        # self.mean_shapes = np.load(os.path.join(self.data_dir, 'data', 'mean_shapes.npy')).astype(np.float32)

        self.xmap = np.array([[i for i in range(640)] for j in range(480)])
        self.ymap = np.array([[j for i in range(640)] for j in range(480)])
        self.sym_ids = [0, 1, 3]    # 0-indexed
        self.norm_scale = 1000.0    # normalization scale
        self.transform = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                  std=[0.229, 0.224, 0.225])])
        self.cat_names = list(CANONICAL_CATEGORIES)
        self.class_name_map = {1: 'bottle_',
                               2: 'bowl_',
                               3: 'camera_',
                               4: 'can_',
                               5: 'laptop_',
                               6: 'mug_'}
        self.models = {}
        with open(os.path.join(self.data_dir, 'data', model_path), 'rb') as f:
            self.models.update(cPickle.load(f))

        self.text_cfg = text_cfg
        self.text_prompt_bank = None
        if text_cfg is not None:
            try:
                self.text_prompt_bank = create_prompt_bank(self.cat_names, text_cfg, base_dir=self.data_dir)
            except (ImportError, FileNotFoundError) as exc:
                print(f"[TextPrompt] {exc}")
                self.text_prompt_bank = None
        self.depth_type = config.get("depth_type", "dinov2_large")
        
        # 初始化视觉受限场景增强器
        self.visual_constraint_cfg = visual_constraint_cfg
        self._init_visual_constraint_augmentation(visual_constraint_cfg)
    
    def _init_visual_constraint_augmentation(self, visual_constraint_cfg):
        """
        初始化视觉受限场景增强器
        
        Args:
            visual_constraint_cfg: 视觉受限场景配置
        """
        if visual_constraint_cfg is None:
            self.test_augmentation = None
            self.visual_constraint_scenario = "normal"
            print("[TestDataset] Visual constraint: disabled (normal scenario)")
        elif isinstance(visual_constraint_cfg, str):
            # 使用预设场景
            self.test_augmentation = create_test_augmentation(scenario=visual_constraint_cfg)
            self.visual_constraint_scenario = visual_constraint_cfg
            print(f"[TestDataset] Visual constraint: enabled (preset scenario: {visual_constraint_cfg})")
        elif isinstance(visual_constraint_cfg, dict):
            # 使用完整配置
            self.test_augmentation = TestAugmentation(visual_constraint_cfg)
            self.visual_constraint_scenario = self.test_augmentation.get_scenario_name()
            print(f"[TestDataset] Visual constraint: enabled (custom config: {self.visual_constraint_scenario})")
        # self.depth_type = "dinov2_large"

    def __len__(self):
        return len(self.result_pkl_list)

    def __getitem__(self, index):
        path = self.result_pkl_list[index]

        with open(path, 'rb') as f:
            data = cPickle.load(f)
        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! segmented by CAMERA+Real
        pred_data = data
        pred_mask = data['pred_masks']

        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! segmented by CAMERA
        # with open(os.path.join(self.data_dir, 'data', 'segmentation_results', 'test_trainedwoMask', path.split('/')[-1]), 'rb') as f:
        #     pred_data = cPickle.load(f)
        # pred_mask = pred_data['pred_mask']

        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! segmented by ImageNet
        # load mask-rcnn detection results
        # img_path = os.path.join(self.data_dir, data['image_path'])
        # img_path = img_path.replace('/data/real/', '/data/Real/')
        # img_path_parsing = img_path.split('/')
        # mrcnn_path = os.path.join('data/mrcnn_results/real_test', 'results_test_{}_{}.pkl'.format(
        #     img_path_parsing[-2], img_path_parsing[-1]))
        # with open(mrcnn_path, 'rb') as f:
        #     pred_data = cPickle.load(f)
        # pred_mask = pred_data['masks']

        image_path = os.path.join(self.data_dir, data['image_path']) #always
        image_path = image_path.replace('/data/real/', '/data/Real/') #always

        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! segmented by CAMERA or CAMERA+Real
        num_instance = len(pred_data['pred_class_ids'])

        with open(image_path + '_label.pkl', 'rb') as f:
            gts = cPickle.load(f)

        # rgb
        rgb = cv2.imread(image_path + '_color.png')[:, :, :3]
        rgb = rgb[:, :, ::-1].copy() #480*640*3, 使用.copy()确保数组连续
        
        # 应用视觉受限场景增强（暗光/遮挡）
        if self.test_augmentation is not None:
            rgb = self.test_augmentation(rgb)

        # nocs
        coord = cv2.imread(image_path + '_coord.png')[:, :, :3]
        coord = coord[:, :, (2, 1, 0)]
        coord = np.array(coord, dtype=np.float32) / 255
        coord[:, :, 2] = 1 - coord[:, :, 2]

        # pts
        cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics
        depth = load_depth_with_fallback(image_path, self.depth_type, prefer_large=True)
        depth = _prepare_depth_array(depth)
        depth = fill_missing(depth, 1, 1)

        xmap = self.xmap
        ymap = self.ymap
        # pts2 = depth.copy() / self.norm_scale
        pts2 = depth.copy()
        pts0 = (xmap - cam_cx) * pts2 / cam_fx
        pts1 = (ymap - cam_cy) * pts2 / cam_fy
        pts = np.transpose(np.stack([pts0, pts1, pts2]), (1,2,0)).astype(np.float32) # 480*640*3
        
        all_rgb = []
        all_nocs = []
        all_pts = []
        all_models = []
        all_cat_ids = []
        all_choose = []
        all_text_embs = []
        flag_instance = torch.zeros(num_instance) == 1

        for j in range(num_instance):
            # LOO过滤：只测试指定类别
            pred_cat_id = pred_data['pred_class_ids'][j]  # 1-indexed
            if self.valid_cat_ids is not None and pred_cat_id not in self.valid_cat_ids:
                continue  # 跳过不在测试类别中的实例
            
            inst_mask = 255 * pred_mask[:, :, j].astype('uint8')
            rmin, rmax, cmin, cmax = get_bbox(pred_data['pred_bboxes'][j])
            mask = inst_mask > 0
            mask = np.logical_and(mask, depth>0)
            choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]

            if len(choose)>16:
                if len(choose) <= self.sample_num:
                    choose_idx = np.random.choice(len(choose), self.sample_num)
                else:
                    choose_idx = np.random.choice(len(choose), self.sample_num, replace=False)
                choose = choose[choose_idx]
                instance_pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :]

                instance_nocs = coord[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :] - 0.5

                instance_rgb = rgb[rmin:rmax, cmin:cmax, :].copy()
                mask1 = mask[rmin:rmax, cmin:cmax] #!!!!
                mask1 = np.repeat(mask1[:, :, np.newaxis], 3, axis=2)
                instance_rgb = rgb[rmin:rmax, cmin:cmax, :].copy() * mask1.astype(int)

                # plt.imshow(instance_rgb)
                # # plt.colorbar()
                # # plt.title('Gaussian Noise2')
                # plt.show()
                # input()

                instance_rgb = instance_rgb.astype(np.uint8)
                instance_rgb = cv2.resize(instance_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

                instance_rgb = self.transform(np.array(instance_rgb))
                crop_w = rmax - rmin
                ratio = self.img_size / crop_w
                col_idx = choose % crop_w
                row_idx = choose // crop_w
                choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)

                cat_id = pred_data['pred_class_ids'][j] - 1 # convert to 0-indexed

                class_name = self.class_name_map[pred_data['pred_class_ids'][j]]

                model = self.models[gts['model_list'][0]].astype(np.float32)
                for gt_class_name in gts['model_list']:
                    if class_name in gt_class_name:
                        model = self.models[gt_class_name].astype(np.float32)
                        break

                all_pts.append(torch.FloatTensor(instance_pts))
                all_rgb.append(torch.FloatTensor(instance_rgb))
                all_nocs.append(torch.FloatTensor(instance_nocs))
                all_models.append(torch.FloatTensor(model))
                all_cat_ids.append(torch.IntTensor([cat_id]).long())
                all_choose.append(torch.IntTensor(choose).long())
                if self.text_prompt_bank is not None:
                    all_text_embs.append(self.text_prompt_bank.get(self.cat_names[cat_id]).clone())
                flag_instance[j] = 1

        ret_dict = {}
        
        # 保存原始图像（用于可视化对比）
        ori_img = cv2.imread(image_path + '_color.png')[:, :, :3]
        ret_dict['ori_img'] = torch.tensor(ori_img)
        # 如果启用了视觉受限场景增强，保存增强后的图像用于可视化
        if self.test_augmentation is not None:
            # 使用 .copy() 避免负步长问题
            augmented_img = self.test_augmentation(ori_img[:, :, ::-1].copy())[:, :, ::-1].copy()
            ret_dict['augmented_img'] = torch.tensor(augmented_img)
            ret_dict['visual_constraint_scenario'] = self.visual_constraint_scenario
        
        # LOO模式下，可能该图像没有目标类别的实例
        ret_dict['gt_class_ids'] = torch.tensor(data['gt_class_ids'])
        ret_dict['gt_bboxes'] = torch.tensor(data['gt_bboxes'])
        ret_dict['gt_RTs'] = torch.tensor(data['gt_RTs'])
        ret_dict['gt_scales'] = torch.tensor(data['gt_scales'])
        ret_dict['gt_handle_visibility'] = torch.tensor(data['gt_handle_visibility'])
        ret_dict['index'] = torch.IntTensor([index])
        
        if len(all_pts) == 0:
            # 该图像没有目标类别的实例，返回空标记
            ret_dict['has_valid_instances'] = False
            ret_dict['pred_class_ids'] = torch.tensor(pred_data['pred_class_ids'])[flag_instance==1]
            ret_dict['pred_bboxes'] = torch.tensor(pred_data['pred_bboxes'])[flag_instance==1]
            ret_dict['pred_scores'] = torch.tensor(pred_data['pred_scores'])[flag_instance==1]
            return ret_dict
        
        ret_dict['has_valid_instances'] = True
        ret_dict['pts'] = torch.stack(all_pts) # N*3
        ret_dict['rgb'] = torch.stack(all_rgb)
        ret_dict['nocs'] = torch.stack(all_nocs)
        ret_dict['choose'] = torch.stack(all_choose)
        ret_dict['model'] = torch.stack(all_models)
        ret_dict['category_label'] = torch.stack(all_cat_ids).squeeze(1)
        if self.text_prompt_bank is not None and len(all_text_embs) > 0:
            ret_dict['text_emb'] = torch.stack([emb.float() for emb in all_text_embs])

        ret_dict['pred_class_ids'] = torch.tensor(pred_data['pred_class_ids'])[flag_instance==1]
        ret_dict['pred_bboxes'] = torch.tensor(pred_data['pred_bboxes'])[flag_instance==1]
        ret_dict['pred_scores'] = torch.tensor(pred_data['pred_scores'])[flag_instance==1]
        return ret_dict





        #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! segmanted by ImageNet Mask-Rcnn
        # num_instance = len(pred_data['class_ids'])
        
        # # print("imge path:", image_path)
        # # assert False
        # with open(image_path + '_label.pkl', 'rb') as f:
        #     gts = cPickle.load(f)
        # # print("num_instance:", num_instance, len(gts['instance_ids']))

        # # rgb
        # rgb = cv2.imread(image_path + '_color.png')[:, :, :3]
        # rgb = rgb[:, :, ::-1] #480*640*3

        # # nocs
        # coord = cv2.imread(image_path + '_coord.png')[:, :, :3]
        # coord = coord[:, :, (2, 1, 0)]
        # coord = np.array(coord, dtype=np.float32) / 255
        # coord[:, :, 2] = 1 - coord[:, :, 2]


        # # pts
        # cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics
        # depth = np.load(image_path + '_dinov2_large_depth.npy')
        # depth = depth.squeeze(0).squeeze(0)
        # depth = fill_missing(depth, 1, 1)
        # # depth = load_depth(image_path) #480*640
        # # depth = fill_missing(depth, self.norm_scale, 1)

        # xmap = self.xmap
        # ymap = self.ymap
        # pts2 = depth.copy()
        # # pts2 = depth.copy() / self.norm_scale
        # pts0 = (xmap - cam_cx) * pts2 / cam_fx
        # pts1 = (ymap - cam_cy) * pts2 / cam_fy
        # pts = np.transpose(np.stack([pts0, pts1, pts2]), (1,2,0)).astype(np.float32) # 480*640*3
        
        # all_rgb = []
        # all_nocs = []
        # all_pts = []
        # all_models = []
        # all_cat_ids = []
        # all_choose = []
        # flag_instance = torch.zeros(num_instance) == 1

        # for j in range(num_instance):
        #     inst_mask = 255 * pred_mask[:, :, j].astype('uint8')
        #     rmin, rmax, cmin, cmax = get_bbox(pred_data['rois'][j])
        #     mask = inst_mask > 0
        #     mask = np.logical_and(mask, depth>0)
        #     choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]

        #     if len(choose)>16:
        #         if len(choose) <= self.sample_num:
        #             choose_idx = np.random.choice(len(choose), self.sample_num)
        #         else:
        #             choose_idx = np.random.choice(len(choose), self.sample_num, replace=False)
        #         choose = choose[choose_idx]
        #         instance_pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :]

        #         instance_nocs = coord[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :] - 0.5

        #         mask1 = mask[rmin:rmax, cmin:cmax] #!!!!
        #         mask1 = np.repeat(mask1[:, :, np.newaxis], 3, axis=2)
        #         instance_rgb = rgb[rmin:rmax, cmin:cmax, :].copy() * mask1.astype(int)
        #         # plt.imshow(instance_rgb)
        #         # plt.colorbar()
        #         # plt.title('Gaussian Noise2')
        #         # plt.show()
        #         instance_rgb = instance_rgb.astype(np.uint8)
        #         instance_rgb = cv2.resize(instance_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        #         instance_rgb = self.transform(np.array(instance_rgb))
        #         crop_w = rmax - rmin
        #         ratio = self.img_size / crop_w
        #         col_idx = choose % crop_w
        #         row_idx = choose // crop_w
        #         choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)

        #         cat_id = pred_data['class_ids'][j] - 1 # convert to 0-indexed

        #         class_name = self.class_name_map[pred_data['class_ids'][j]]

        #         model = self.models[gts['model_list'][0]].astype(np.float32)
        #         for gt_class_name in gts['model_list']:
        #             if class_name in gt_class_name:
        #                 model = self.models[gt_class_name].astype(np.float32)
        #                 break

        #         all_pts.append(torch.FloatTensor(instance_pts))
        #         all_rgb.append(torch.FloatTensor(instance_rgb))
        #         all_nocs.append(torch.FloatTensor(instance_nocs))
        #         all_models.append(torch.FloatTensor(model))
        #         all_cat_ids.append(torch.IntTensor([cat_id]).long())
        #         all_choose.append(torch.IntTensor(choose).long())
        #         flag_instance[j] = 1

        # ret_dict = {}
        # ret_dict['pts'] = torch.stack(all_pts) # N*3
        # ret_dict['rgb'] = torch.stack(all_rgb)
        # ret_dict['ori_img'] = torch.tensor(cv2.imread(image_path + '_color.png')[:, :, :3])
        # ret_dict['nocs'] = torch.stack(all_nocs)
        # ret_dict['choose'] = torch.stack(all_choose)
        # ret_dict['model'] = torch.stack(all_models)
        # ret_dict['category_label'] = torch.stack(all_cat_ids).squeeze(1)

        # #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        # # with open(img_path + '_label.pkl', 'rb') as f:
        # #     gts = cPickle.load(f)
        # # ret_dict['gt_class_ids'] = gts['class_ids']
        # # ret_dict['gt_bboxes'] = gts['bboxes']
        # # ret_dict['gt_RTs'] = gts['poses']
        # # ret_dict['gt_scales'] = gts['size']
        # # ret_dict['gt_handle_visibility'] = gts['handle_visibility']

        # ret_dict['gt_class_ids'] = torch.tensor(data['gt_class_ids'])
        # ret_dict['gt_bboxes'] = torch.tensor(data['gt_bboxes'])
        # ret_dict['gt_RTs'] = torch.tensor(data['gt_RTs'])
        # ret_dict['gt_scales'] = torch.tensor(data['gt_scales'])
        # ret_dict['gt_handle_visibility'] = torch.tensor(data['gt_handle_visibility'])

        # ret_dict['pred_class_ids'] = torch.tensor(pred_data['class_ids'])[flag_instance==1]
        # ret_dict['pred_bboxes'] = torch.tensor(pred_data['rois'])[flag_instance==1]
        # ret_dict['pred_scores'] = torch.tensor(pred_data['scores'])[flag_instance==1]
        # ret_dict['index'] = torch.IntTensor([index])
        # return ret_dict




class TestCAMERADataset():
    def __init__(self, config, data_dir, text_cfg=None, visual_constraint_cfg=None):
        """
        CAMERA测试数据集
        
        Args:
            config: 测试配置
            data_dir: 数据目录
            text_cfg: 文本条件配置
            visual_constraint_cfg: 视觉受限场景配置
        """
        dataset='camera_val'
        self.dataset = dataset
        self.data_dir = data_dir
        self.img_size = 192
        self.sample_num = config.sample_num

        # result_pkl_list = glob.glob(os.path.join(self.data_dir, 'data', 'mrcnn_results', dataset, 'results_*.pkl'))
        result_pkl_list = glob.glob(os.path.join(self.data_dir, 'data', 'segmentation_results', 'CAMERA25', 'results_*.pkl'))
        self.result_pkl_list = sorted(result_pkl_list)
        n_image = len(result_pkl_list)
        print('no. of test images: {}\n'.format(n_image))

        self.xmap = np.array([[i for i in range(640)] for j in range(480)])
        self.ymap = np.array([[j for i in range(640)] for j in range(480)])
        self.sym_ids = [0, 1, 3]    # 0-indexed
        # self.norm_scale = 1000.0    # normalization scale
        self.transform = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                  std=[0.229, 0.224, 0.225])])
        if dataset == 'real_test':
            self.intrinsics = [591.0125, 590.16775, 322.525, 244.11084]
        else:
            self.intrinsics = [577.5, 577.5, 319.5, 239.5]

        self.cat_names = list(CANONICAL_CATEGORIES)
        self.text_cfg = text_cfg
        self.text_prompt_bank = None
        if text_cfg is not None:
            try:
                self.text_prompt_bank = create_prompt_bank(self.cat_names, text_cfg, base_dir=self.data_dir)
            except (ImportError, FileNotFoundError) as exc:
                print(f"[TextPrompt] {exc}")
                self.text_prompt_bank = None
        self.depth_type = config.get("depth_type", "dinov2")
        
        # 初始化视觉受限场景增强器
        self.visual_constraint_cfg = visual_constraint_cfg
        self._init_visual_constraint_augmentation(visual_constraint_cfg)
    
    def _init_visual_constraint_augmentation(self, visual_constraint_cfg):
        """初始化视觉受限场景增强器"""
        if visual_constraint_cfg is None:
            self.test_augmentation = None
            self.visual_constraint_scenario = "normal"
            print("[TestCAMERADataset] Visual constraint: disabled (normal scenario)")
        elif isinstance(visual_constraint_cfg, str):
            self.test_augmentation = create_test_augmentation(scenario=visual_constraint_cfg)
            self.visual_constraint_scenario = visual_constraint_cfg
            print(f"[TestCAMERADataset] Visual constraint: enabled (preset scenario: {visual_constraint_cfg})")
        elif isinstance(visual_constraint_cfg, dict):
            self.test_augmentation = TestAugmentation(visual_constraint_cfg)
            self.visual_constraint_scenario = self.test_augmentation.get_scenario_name()
            print(f"[TestCAMERADataset] Visual constraint: enabled (custom config: {self.visual_constraint_scenario})")

    def __len__(self):
        return len(self.result_pkl_list)

    def __getitem__(self, index):
        path = self.result_pkl_list[index]

        with open(path, 'rb') as f:
            pred_data = cPickle.load(f)

        image_path = os.path.join(self.data_dir, pred_data['image_path'])
        pred_mask = pred_data['pred_masks']
        num_instance = len(pred_data['pred_class_ids'])

        # rgb
        rgb = cv2.imread(image_path + '_color.png')[:, :, :3]
        rgb = rgb[:, :, ::-1].copy() #480*640*3, 使用.copy()确保数组连续
        
        # 应用视觉受限场景增强（暗光/遮挡）
        if self.test_augmentation is not None:
            rgb = self.test_augmentation(rgb)
        
        # pts
        cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics
        depth = load_depth_with_fallback(image_path, self.depth_type, prefer_large=True)
        depth = _prepare_depth_array(depth)
        depth = np.ascontiguousarray(depth).astype(np.float32, copy=False)
        if self.dataset == 'real_test':
            depth = fill_missing(depth, 1, 1)

        xmap = self.xmap
        ymap = self.ymap
        # pts2 = depth.copy() / self.norm_scale
        pts2 = depth.copy()
        pts0 = (xmap - cam_cx) * pts2 / cam_fx
        pts1 = (ymap - cam_cy) * pts2 / cam_fy
        pts = np.transpose(np.stack([pts0, pts1, pts2]), (1,2,0)).astype(np.float32) # 480*640*3

        all_rgb = []
        all_pts = []
        all_cat_ids = []
        flag_instance = torch.zeros(num_instance) == 1
        all_text_embs = []

        for j in range(num_instance):
            inst_mask = 255 * pred_mask[:, :, j].astype('uint8')
            mask = inst_mask > 0
            mask = np.logical_and(mask, depth>0)
            rmin, rmax, cmin, cmax = get_bbox_from_mask(mask)
            choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]

            if len(choose)>16:
                if len(choose) <= self.sample_num:
                    choose_idx = np.random.choice(len(choose), self.sample_num)
                else:
                    choose_idx = np.random.choice(len(choose), self.sample_num, replace=False)
                choose = choose[choose_idx]
                instance_pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :]

                mask1 = mask[rmin:rmax, cmin:cmax] #!!!!
                mask1 = np.repeat(mask1[:, :, np.newaxis], 3, axis=2)
                instance_rgb = rgb[rmin:rmax, cmin:cmax, :].copy() * mask1.astype(int)
                # plt.imshow(instance_rgb)
                # plt.colorbar()
                # plt.title('Gaussian Noise2')
                # plt.show()

                instance_rgb = instance_rgb.astype(np.uint8)
                instance_rgb = cv2.resize(instance_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                instance_rgb = self.transform(np.array(instance_rgb))

                crop_w = rmax - rmin
                ratio = self.img_size / crop_w
                col_idx = choose % crop_w
                row_idx = choose // crop_w
                choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)

                cat_id = pred_data['pred_class_ids'][j] - 1 # convert to 0-indexed

                all_pts.append(torch.FloatTensor(instance_pts))
                all_rgb.append(torch.FloatTensor(instance_rgb))
                all_cat_ids.append(torch.IntTensor([cat_id]).long())
                if self.text_prompt_bank is not None:
                    all_text_embs.append(self.text_prompt_bank.get(self.cat_names[cat_id]).clone())
                
                flag_instance[j] = 1

        ret_dict = {}

        # 保存原始图像
        ori_img = cv2.imread(image_path + '_color.png')[:, :, :3]
        ret_dict['ori_img'] = torch.tensor(ori_img)
        
        # 如果启用了视觉受限场景增强，保存增强后的图像用于可视化
        if self.test_augmentation is not None:
            # 使用 .copy() 避免负步长问题
            augmented_img = self.test_augmentation(ori_img[:, :, ::-1].copy())[:, :, ::-1].copy()
            ret_dict['augmented_img'] = torch.tensor(augmented_img)
            ret_dict['visual_constraint_scenario'] = self.visual_constraint_scenario

        ret_dict['gt_class_ids'] = torch.tensor(pred_data['gt_class_ids'])
        ret_dict['gt_bboxes'] = torch.tensor(pred_data['gt_bboxes'])
        ret_dict['gt_RTs'] = torch.tensor(pred_data['gt_RTs'])
        ret_dict['gt_scales'] = torch.tensor(pred_data['gt_scales'])
        ret_dict['gt_handle_visibility'] = torch.tensor(pred_data['gt_handle_visibility'])

        ret_dict['index'] = index

        if len(all_pts) == 0:
            ret_dict['pred_class_ids'] = torch.tensor(pred_data['pred_class_ids'])
            ret_dict['pred_bboxes'] = torch.tensor(pred_data['pred_bboxes'])
            ret_dict['pred_scores'] = torch.tensor(pred_data['pred_scores'])

        else:
            ret_dict['pts'] = torch.stack(all_pts) # N*3
            ret_dict['rgb'] = torch.stack(all_rgb)
            ret_dict['category_label'] = torch.stack(all_cat_ids).squeeze(1)
            ret_dict['pred_class_ids'] = torch.tensor(pred_data['pred_class_ids'])[flag_instance==1]
            ret_dict['pred_bboxes'] = torch.tensor(pred_data['pred_bboxes'])[flag_instance==1]
            ret_dict['pred_scores'] = torch.tensor(pred_data['pred_scores'])[flag_instance==1]
            if self.text_prompt_bank is not None and len(all_text_embs) > 0:
                ret_dict['text_emb'] = torch.stack([emb.float() for emb in all_text_embs])

        return ret_dict
