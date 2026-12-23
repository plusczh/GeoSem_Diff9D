"""
视觉受限场景数据增强可视化对比脚本

本脚本用于可视化对比原始图像与视觉受限场景（重度暗光、重度遮挡）增强后的图像效果。
随机选取测试集中的图像，生成对比可视化结果。

使用方法:
    python visualize_visual_constraint.py --num_images 5 --output_dir visual_constraint_compare
"""

import os
import sys
import glob
import random
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pickle as cPickle

# 添加项目路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from provider.test_augmentation import create_test_augmentation, TestAugmentation


def load_test_images(data_dir, num_images=5, seed=42):
    """
    从测试数据集中随机加载图像
    
    Args:
        data_dir: 数据目录
        num_images: 要加载的图像数量
        seed: 随机种子
    
    Returns:
        图像路径列表
    """
    # 获取所有测试结果pkl文件
    result_pkl_list = glob.glob(os.path.join(data_dir, 'data', 'segmentation_results', 
                                              'test_trainedwithMask', 'results_*.pkl'))
    
    if not result_pkl_list:
        # 尝试其他可能的路径
        result_pkl_list = glob.glob(os.path.join(data_dir, 'data', 'mrcnn_results', 
                                                  'real_test', 'results_*.pkl'))
    
    if not result_pkl_list:
        raise FileNotFoundError(f"Test data files not found, please check path: {data_dir}")
    
    print(f"Found {len(result_pkl_list)} test images")
    
    # 设置随机种子并随机选择
    random.seed(seed)
    selected_pkls = random.sample(result_pkl_list, min(num_images, len(result_pkl_list)))
    
    image_paths = []
    for pkl_path in selected_pkls:
        with open(pkl_path, 'rb') as f:
            data = cPickle.load(f)
        
        image_path = os.path.join(data_dir, data['image_path'])
        image_path = image_path.replace('/data/real/', '/data/Real/')
        
        # 检查图像是否存在
        color_path = image_path + '_color.png'
        if os.path.exists(color_path):
            image_paths.append(image_path)
    
    return image_paths


def apply_augmentation_scenarios(image, scenarios=['low_light_severe', 'occlusion_severe']):
    """
    对图像应用多个增强场景
    
    Args:
        image: 输入图像 (BGR格式)
        scenarios: 要应用的场景列表
    
    Returns:
        字典，包含各场景增强后的图像
    """
    results = {'original': image.copy()}
    
    for scenario in scenarios:
        augmentor = create_test_augmentation(scenario=scenario)
        # 转换为RGB进行增强，因为test_augmentation期望RGB输入
        rgb_image = image[:, :, ::-1].copy()
        augmented_rgb = augmentor(rgb_image)
        # 转回BGR
        augmented_bgr = augmented_rgb[:, :, ::-1].copy()
        results[scenario] = augmented_bgr
    
    return results


def create_comparison_figure(image_path, augmented_results, output_path, 
                            scenario_names=None, figsize=(15, 5)):
    """
    创建对比可视化图像
    
    Args:
        image_path: 原始图像路径（用于标题）
        augmented_results: 增强结果字典
        output_path: 输出路径
        scenario_names: 场景显示名称映射
        figsize: 图像尺寸
    """
    if scenario_names is None:
        scenario_names = {
            'original': 'Original Image',
            'low_light_severe': 'Low-Light Severe\n(brightness=10%)',
            'occlusion_severe': 'Occlusion Severe\n(ratio=50%, random polygon)'
        }
    
    num_scenarios = len(augmented_results)
    fig, axes = plt.subplots(1, num_scenarios, figsize=figsize)
    
    if num_scenarios == 1:
        axes = [axes]
    
    # 设置中文字体（如果可用）
    try:
        # 尝试使用系统中文字体
        font_path = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
        if os.path.exists(font_path):
            plt.rcParams['font.family'] = ['WenQuanYi Micro Hei']
        else:
            # 回退到默认字体
            plt.rcParams['font.family'] = ['DejaVu Sans']
    except:
        pass
    
    for idx, (scenario, image) in enumerate(augmented_results.items()):
        ax = axes[idx]
        # OpenCV使用BGR，matplotlib使用RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb_image)
        ax.set_title(scenario_names.get(scenario, scenario), fontsize=11, pad=10)
        ax.axis('off')
    
    # 添加整体标题
    image_name = os.path.basename(image_path)
    fig.suptitle(f'Visual Constraint Augmentation Comparison\n{image_name}', fontsize=13, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"Saved comparison: {output_path}")


def create_grid_comparison(all_results, output_path, figsize=(18, 24)):
    """
    创建网格对比图，将所有图像的对比放在一起
    
    Args:
        all_results: 所有图像的增强结果列表
        output_path: 输出路径
        figsize: 图像尺寸
    """
    num_images = len(all_results)
    num_scenarios = 3  # original, low_light_severe, occlusion_severe
    
    fig, axes = plt.subplots(num_images, num_scenarios, figsize=figsize)
    
    scenario_titles = {
        'original': 'Original Image',
        'low_light_severe': 'Low-Light Severe',
        'occlusion_severe': 'Occlusion Severe'
    }
    
    scenario_order = ['original', 'low_light_severe', 'occlusion_severe']
    
    for row_idx, (image_path, augmented_results) in enumerate(all_results):
        for col_idx, scenario in enumerate(scenario_order):
            if num_images == 1:
                ax = axes[col_idx]
            else:
                ax = axes[row_idx, col_idx]
            
            image = augmented_results[scenario]
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb_image)
            
            # 第一行添加列标题
            if row_idx == 0:
                ax.set_title(scenario_titles[scenario], fontsize=12, fontweight='bold', pad=10)
            
            # 第一列添加行标签
            if col_idx == 0:
                image_name = os.path.basename(image_path).replace('_color', '')
                ax.set_ylabel(f'Image {row_idx + 1}', fontsize=10, rotation=0, 
                             labelpad=50, va='center')
            
            ax.axis('off')
    
    fig.suptitle('Visual Constraint Augmentation Overview', 
                 fontsize=16, fontweight='bold', y=1.01)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"\nSaved overview: {output_path}")


def create_detail_comparison(image, image_path, output_path, figsize=(20, 10)):
    """
    创建详细对比图，包含所有增强程度的对比
    
    Args:
        image: 原始图像
        image_path: 图像路径
        output_path: 输出路径
        figsize: 图像尺寸
    """
    # 所有暗光场景
    low_light_scenarios = ['low_light_mild', 'low_light_moderate', 'low_light_severe']
    # 所有遮挡场景
    occlusion_scenarios = ['occlusion_mild', 'occlusion_moderate', 'occlusion_severe']
    
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    
    # 第一行：暗光场景
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(rgb_image)
    axes[0, 0].set_title('Original', fontsize=10)
    axes[0, 0].axis('off')
    
    low_light_titles = {
        'low_light_mild': 'Low-Light Mild\n(brightness=50%)',
        'low_light_moderate': 'Low-Light Moderate\n(brightness=30%)',
        'low_light_severe': 'Low-Light Severe\n(brightness=10%)'
    }
    
    for idx, scenario in enumerate(low_light_scenarios):
        augmentor = create_test_augmentation(scenario=scenario)
        augmented = augmentor(image[:, :, ::-1].copy())[:, :, ::-1]
        rgb_augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)
        axes[0, idx + 1].imshow(rgb_augmented)
        axes[0, idx + 1].set_title(low_light_titles[scenario], fontsize=10)
        axes[0, idx + 1].axis('off')
    
    # 第二行：遮挡场景
    axes[1, 0].imshow(rgb_image)
    axes[1, 0].set_title('Original', fontsize=10)
    axes[1, 0].axis('off')
    
    occlusion_titles = {
        'occlusion_mild': 'Occlusion Mild\n(ratio=15%, 2 rects)',
        'occlusion_moderate': 'Occlusion Moderate\n(ratio=30%, 3 rects)',
        'occlusion_severe': 'Occlusion Severe\n(ratio=50%, 5 random)'
    }
    
    for idx, scenario in enumerate(occlusion_scenarios):
        augmentor = create_test_augmentation(scenario=scenario)
        augmented = augmentor(image[:, :, ::-1].copy())[:, :, ::-1]
        rgb_augmented = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)
        axes[1, idx + 1].imshow(rgb_augmented)
        axes[1, idx + 1].set_title(occlusion_titles[scenario], fontsize=10)
        axes[1, idx + 1].axis('off')
    
    # 添加行标签
    axes[0, 0].text(-0.15, 0.5, 'Low-Light\nScenarios', transform=axes[0, 0].transAxes,
                    fontsize=12, fontweight='bold', va='center', ha='right')
    axes[1, 0].text(-0.15, 0.5, 'Occlusion\nScenarios', transform=axes[1, 0].transAxes,
                    fontsize=12, fontweight='bold', va='center', ha='right')
    
    image_name = os.path.basename(image_path)
    fig.suptitle(f'Visual Constraint Severity Comparison\n{image_name}', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"Saved detail: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='视觉受限场景数据增强可视化对比')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='数据目录路径 (默认: 项目根目录)')
    parser.add_argument('--num_images', type=int, default=5,
                        help='要可视化的图像数量 (默认: 5)')
    parser.add_argument('--output_dir', type=str, default='visual_constraint_compare',
                        help='输出目录 (默认: visual_constraint_compare)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--detailed', action='store_true',
                        help='是否生成详细对比图（包含所有增强程度）')
    args = parser.parse_args()
    
    # 设置数据目录 (与test.py保持一致，data_dir指向项目根目录)
    data_dir = args.data_dir if args.data_dir else BASE_DIR
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    # 创建输出目录
    output_dir = os.path.join(BASE_DIR, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # 加载测试图像
    print(f"\nLoading test images from {data_dir}...")
    try:
        image_paths = load_test_images(data_dir, args.num_images, args.seed)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print(f"Selected {len(image_paths)} images for visualization\n")
    
    # 存储所有结果用于生成总览图
    all_results = []
    
    # 对每张图像进行增强并可视化
    for idx, image_path in enumerate(image_paths):
        print(f"Processing image {idx + 1}/{len(image_paths)}: {os.path.basename(image_path)}")
        
        # 读取图像
        color_path = image_path + '_color.png'
        image = cv2.imread(color_path)
        
        if image is None:
            print(f"  Warning: Cannot read image: {color_path}")
            continue
        
        # 应用增强场景
        augmented_results = apply_augmentation_scenarios(
            image, 
            scenarios=['low_light_severe', 'occlusion_severe']
        )
        
        all_results.append((image_path, augmented_results))
        
        # 保存单张对比图
        image_name = os.path.basename(image_path).replace('/', '_')
        output_path = os.path.join(output_dir, f'compare_{idx + 1}_{image_name}.png')
        create_comparison_figure(image_path, augmented_results, output_path)
        
        # 如果启用详细模式，生成详细对比图
        if args.detailed:
            detail_output_path = os.path.join(output_dir, f'detail_{idx + 1}_{image_name}.png')
            create_detail_comparison(image, image_path, detail_output_path)
    
    # 生成总览对比图
    if len(all_results) > 0:
        grid_output_path = os.path.join(output_dir, 'overview_comparison.png')
        # 调整图像尺寸
        fig_height = 5 * len(all_results)
        create_grid_comparison(all_results, grid_output_path, figsize=(18, fig_height))
    
    print(f"\nDone! All visualizations saved to: {output_dir}")
    print(f"  - Individual comparisons: compare_*.png")
    print(f"  - Overview comparison: overview_comparison.png")
    if args.detailed:
        print(f"  - Detailed comparisons: detail_*.png")


if __name__ == '__main__':
    main()

