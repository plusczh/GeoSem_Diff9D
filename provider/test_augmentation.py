"""
视觉受限场景测试增强模块

根据论文《基于几何语义扩散的开放词汇单目9D位姿估计》中的鲁棒性分析实验，
本模块实现以下视觉受限场景的测试增强：

1. 暗光场景（Low-Light）：模拟光照不足的情况
   - 通过降低图像亮度和对比度来模拟暗光环境
   - 可配置不同程度的暗光强度

2. 遮挡场景（Occlusion）：模拟物体被遮挡的情况
   - 通过在图像上随机添加遮挡区域来模拟遮挡
   - 支持矩形遮挡和随机形状遮挡
   - 可配置遮挡比例和遮挡数量
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict, Any, Union
import random


class TestAugmentation:
    """测试时图像增强类，用于模拟视觉受限场景"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化测试增强器
        
        Args:
            config: 配置字典，包含以下可选参数：
                - low_light:
                    - enable: bool, 是否启用暗光增强
                    - brightness_factor: float, 亮度因子 (0.0-1.0)，越小越暗
                    - gamma: float, gamma校正值，>1变暗，<1变亮
                    - noise_level: float, 添加的噪声水平
                - occlusion:
                    - enable: bool, 是否启用遮挡增强
                    - occlusion_ratio: float, 遮挡面积比例 (0.0-1.0)
                    - num_occlusions: int, 遮挡块数量
                    - occlusion_type: str, 遮挡类型 ('rect', 'ellipse', 'random')
                    - occlusion_color: tuple/str, 遮挡颜色 (B,G,R) 或 'random'
        """
        self.config = config or {}
        
        # 暗光配置
        self.low_light_cfg = self.config.get('low_light', {})
        self.low_light_enable = self.low_light_cfg.get('enable', False)
        self.brightness_factor = self.low_light_cfg.get('brightness_factor', 0.3)
        self.gamma = self.low_light_cfg.get('gamma', 2.0)
        self.noise_level = self.low_light_cfg.get('noise_level', 0.02)
        
        # 遮挡配置
        self.occlusion_cfg = self.config.get('occlusion', {})
        self.occlusion_enable = self.occlusion_cfg.get('enable', False)
        self.occlusion_ratio = self.occlusion_cfg.get('occlusion_ratio', 0.3)
        self.num_occlusions = self.occlusion_cfg.get('num_occlusions', 3)
        self.occlusion_type = self.occlusion_cfg.get('occlusion_type', 'rect')
        self.occlusion_color = self.occlusion_cfg.get('occlusion_color', (0, 0, 0))
        
    def apply_low_light(self, image: np.ndarray) -> np.ndarray:
        """
        应用暗光增强
        
        模拟暗光环境，通过以下步骤：
        1. 降低整体亮度
        2. 应用gamma校正使暗部更暗
        3. 可选添加噪声模拟低光噪声
        
        Args:
            image: 输入图像 (H, W, C)，值域 [0, 255]
            
        Returns:
            处理后的暗光图像
        """
        if not self.low_light_enable:
            return image
            
        # 确保图像是浮点型
        img_float = image.astype(np.float32) / 255.0
        
        # 1. 降低亮度
        img_dark = img_float * self.brightness_factor
        
        # 2. Gamma校正（gamma > 1 会使图像变暗，尤其是暗部）
        img_dark = np.power(img_dark, self.gamma)
        
        # 3. 添加低光噪声（可选）
        if self.noise_level > 0:
            noise = np.random.normal(0, self.noise_level, img_dark.shape)
            img_dark = img_dark + noise
        
        # 裁剪到有效范围并转换回uint8
        img_dark = np.clip(img_dark, 0, 1)
        img_dark = (img_dark * 255).astype(np.uint8)
        
        return img_dark
    
    def apply_occlusion(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
                        bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """
        应用遮挡增强
        
        在图像上添加遮挡区域来模拟物体被遮挡的情况
        
        Args:
            image: 输入图像 (H, W, C)
            mask: 可选，物体掩码，用于在物体区域内添加遮挡
            bbox: 可选，边界框 (rmin, rmax, cmin, cmax)，用于限制遮挡范围
            
        Returns:
            添加遮挡后的图像
        """
        if not self.occlusion_enable:
            return image
            
        h, w = image.shape[:2]
        result = image.copy()
        
        # 确定遮挡区域范围
        if bbox is not None:
            rmin, rmax, cmin, cmax = bbox
            region_h, region_w = rmax - rmin, cmax - cmin
        else:
            rmin, cmin = 0, 0
            region_h, region_w = h, w
        
        # 计算单个遮挡块的目标面积
        total_area = region_h * region_w
        target_occluded_area = total_area * self.occlusion_ratio
        area_per_occlusion = target_occluded_area / self.num_occlusions
        
        # 获取遮挡颜色
        def get_occlusion_color():
            if isinstance(self.occlusion_color, str) and self.occlusion_color == 'random':
                return tuple(np.random.randint(0, 256, 3).tolist())
            return self.occlusion_color
        
        for _ in range(self.num_occlusions):
            color = get_occlusion_color()
            
            if self.occlusion_type == 'rect':
                # 矩形遮挡
                occ_size = int(np.sqrt(area_per_occlusion))
                occ_w = int(occ_size * np.random.uniform(0.5, 1.5))
                occ_h = int(area_per_occlusion / max(occ_w, 1))
                
                # 确保遮挡块在有效范围内
                occ_w = min(occ_w, region_w)
                occ_h = min(occ_h, region_h)
                
                # 随机位置
                x = cmin + np.random.randint(0, max(region_w - occ_w, 1))
                y = rmin + np.random.randint(0, max(region_h - occ_h, 1))
                
                cv2.rectangle(result, (x, y), (x + occ_w, y + occ_h), color, -1)
                
            elif self.occlusion_type == 'ellipse':
                # 椭圆遮挡
                occ_size = int(np.sqrt(area_per_occlusion / np.pi))
                axis_a = int(occ_size * np.random.uniform(0.7, 1.3))
                axis_b = int(area_per_occlusion / (np.pi * max(axis_a, 1)))
                
                # 确保椭圆在有效范围内
                axis_a = min(axis_a, region_w // 2)
                axis_b = min(axis_b, region_h // 2)
                
                # 随机中心点
                cx = cmin + axis_a + np.random.randint(0, max(region_w - 2 * axis_a, 1))
                cy = rmin + axis_b + np.random.randint(0, max(region_h - 2 * axis_b, 1))
                
                angle = np.random.randint(0, 180)
                cv2.ellipse(result, (cx, cy), (axis_a, axis_b), angle, 0, 360, color, -1)
                
            elif self.occlusion_type == 'random':
                # 随机多边形遮挡
                num_points = np.random.randint(3, 8)
                occ_size = int(np.sqrt(area_per_occlusion))
                
                # 生成随机中心点
                cx = cmin + np.random.randint(occ_size, max(region_w - occ_size, occ_size + 1))
                cy = rmin + np.random.randint(occ_size, max(region_h - occ_size, occ_size + 1))
                
                # 生成随机多边形顶点
                angles = np.sort(np.random.uniform(0, 2 * np.pi, num_points))
                radii = np.random.uniform(occ_size * 0.3, occ_size * 0.7, num_points)
                
                points = []
                for angle, radius in zip(angles, radii):
                    x = int(cx + radius * np.cos(angle))
                    y = int(cy + radius * np.sin(angle))
                    x = np.clip(x, 0, w - 1)
                    y = np.clip(y, 0, h - 1)
                    points.append([x, y])
                
                points = np.array(points, dtype=np.int32)
                cv2.fillPoly(result, [points], color)
        
        return result
    
    def __call__(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
                 bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """
        应用所有启用的增强
        
        Args:
            image: 输入图像
            mask: 可选物体掩码
            bbox: 可选边界框
            
        Returns:
            增强后的图像
        """
        result = image.copy()
        
        # 先应用暗光增强
        if self.low_light_enable:
            result = self.apply_low_light(result)
        
        # 再应用遮挡增强
        if self.occlusion_enable:
            result = self.apply_occlusion(result, mask, bbox)
        
        return result
    
    def get_scenario_name(self) -> str:
        """获取当前场景名称"""
        scenarios = []
        if self.low_light_enable:
            scenarios.append(f"lowlight_b{self.brightness_factor}_g{self.gamma}")
        if self.occlusion_enable:
            scenarios.append(f"occlusion_r{self.occlusion_ratio}_n{self.num_occlusions}")
        
        if not scenarios:
            return "normal"
        return "_".join(scenarios)


def create_test_augmentation(config: Optional[Dict[str, Any]] = None,
                             scenario: Optional[str] = None) -> TestAugmentation:
    """
    工厂函数：根据场景名称创建测试增强器
    
    Args:
        config: 完整配置字典
        scenario: 预设场景名称，可选值：
            - 'normal': 无增强
            - 'low_light_mild': 轻度暗光 (brightness=0.5)
            - 'low_light_moderate': 中度暗光 (brightness=0.3)
            - 'low_light_severe': 重度暗光 (brightness=0.1)
            - 'occlusion_mild': 轻度遮挡 (ratio=0.15)
            - 'occlusion_moderate': 中度遮挡 (ratio=0.3)
            - 'occlusion_severe': 重度遮挡 (ratio=0.5)
            - 'combined_moderate': 中度暗光+中度遮挡
            - 'combined_severe': 重度暗光+重度遮挡
            
    Returns:
        配置好的 TestAugmentation 实例
    """
    # 预设场景配置
    PRESET_SCENARIOS = {
        'normal': {},
        
        # 暗光场景
        'low_light_mild': {
            'low_light': {
                'enable': True,
                'brightness_factor': 0.5,
                'gamma': 1.5,
                'noise_level': 0.01
            }
        },
        'low_light_moderate': {
            'low_light': {
                'enable': True,
                'brightness_factor': 0.3,
                'gamma': 2.0,
                'noise_level': 0.02
            }
        },
        'low_light_severe': {
            'low_light': {
                'enable': True,
                'brightness_factor': 0.1,   # 10%亮度，极弱光源环境
                'gamma': 1.0,               # 不额外gamma校正，保持真实10%亮度
                'noise_level': 0.03
            }
        },
        
        # 遮挡场景
        'occlusion_mild': {
            'occlusion': {
                'enable': True,
                'occlusion_ratio': 0.15,
                'num_occlusions': 2,
                'occlusion_type': 'rect',
                'occlusion_color': (0, 0, 0)
            }
        },
        'occlusion_moderate': {
            'occlusion': {
                'enable': True,
                'occlusion_ratio': 0.3,
                'num_occlusions': 3,
                'occlusion_type': 'rect',
                'occlusion_color': (0, 0, 0)
            }
        },
        'occlusion_severe': {
            'occlusion': {
                'enable': True,
                'occlusion_ratio': 0.5,
                'num_occlusions': 5,
                'occlusion_type': 'random',
                'occlusion_color': (0, 0, 0)
            }
        },
        
        # 组合场景
        'combined_moderate': {
            'low_light': {
                'enable': True,
                'brightness_factor': 0.3,
                'gamma': 2.0,
                'noise_level': 0.02
            },
            'occlusion': {
                'enable': True,
                'occlusion_ratio': 0.3,
                'num_occlusions': 3,
                'occlusion_type': 'rect',
                'occlusion_color': (0, 0, 0)
            }
        },
        'combined_severe': {
            'low_light': {
                'enable': True,
                'brightness_factor': 0.1,   # 与low_light_severe保持一致
                'gamma': 1.0,
                'noise_level': 0.03
            },
            'occlusion': {
                'enable': True,
                'occlusion_ratio': 0.5,
                'num_occlusions': 5,
                'occlusion_type': 'random',
                'occlusion_color': (0, 0, 0)
            }
        }
    }
    
    # 如果指定了场景，使用预设配置
    if scenario is not None:
        if scenario not in PRESET_SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list(PRESET_SCENARIOS.keys())}")
        config = PRESET_SCENARIOS[scenario]
    
    return TestAugmentation(config)


def get_available_scenarios() -> list:
    """获取所有可用的预设场景名称"""
    return [
        'normal',
        'low_light_mild', 'low_light_moderate', 'low_light_severe',
        'occlusion_mild', 'occlusion_moderate', 'occlusion_severe',
        'combined_moderate', 'combined_severe'
    ]

