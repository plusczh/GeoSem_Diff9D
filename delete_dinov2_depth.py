#!/usr/bin/env python3
"""
临时脚本：删除 data/CAMERA 目录中所有 _dinov2_depth.npy 文件
"""
import os
import glob
from tqdm import tqdm

def find_and_delete_dinov2_depth_files(root_dir):
    """查找并删除所有 _dinov2_depth.npy 文件"""
    
    # 使用 glob 递归查找所有匹配的文件
    pattern = os.path.join(root_dir, "**", "*_dinov2_depth.npy")
    files_to_delete = glob.glob(pattern, recursive=True)
    
    total_files = len(files_to_delete)
    
    if total_files == 0:
        print("未找到任何 _dinov2_depth.npy 文件")
        return
    
    print(f"找到 {total_files} 个 _dinov2_depth.npy 文件")
    print("开始删除...")
    
    deleted_count = 0
    failed_count = 0
    
    # 使用 tqdm 显示进度
    for file_path in tqdm(files_to_delete, desc="删除进度", unit="文件"):
        try:
            os.remove(file_path)
            deleted_count += 1
        except Exception as e:
            print(f"\n删除失败: {file_path}")
            print(f"错误信息: {e}")
            failed_count += 1
    
    print("\n" + "="*50)
    print(f"删除完成！")
    print(f"成功删除: {deleted_count} 个文件")
    if failed_count > 0:
        print(f"删除失败: {failed_count} 个文件")
    print("="*50)

if __name__ == "__main__":
    # data/CAMERA 目录的路径
    camera_dir = "/mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D/data/CAMERA"
    
    if not os.path.exists(camera_dir):
        print(f"错误: 目录不存在: {camera_dir}")
        exit(1)
    
    find_and_delete_dinov2_depth_files(camera_dir)

