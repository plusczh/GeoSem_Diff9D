#!/bin/bash
# 启动训练并自动管理缓存清理
# 使用方法: ./start_training_with_cleaner.sh [config_file] [gpu_id]

CONFIG=${1:-"config/rgb_diffusion_pose_dinov3.yaml"}
GPU=${2:-"1"}

echo "=================================================="
echo "启动训练 + 自动缓存清理系统"
echo "配置文件: $CONFIG"
echo "GPU: $GPU"
echo "=================================================="

# 检查是否有root权限（缓存清理需要）
if [ "$EUID" -eq 0 ]; then
    echo "✓ 检测到root权限，可以自动清理缓存"
    HAS_ROOT=1
else
    echo "⚠ 警告: 没有root权限，缓存清理可能失败"
    echo "建议使用: sudo ./start_training_with_cleaner.sh"
    read -p "继续运行? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    HAS_ROOT=0
fi

# 停止旧的训练进程
echo ""
echo "检查旧的训练进程..."
OLD_PIDS=$(pgrep -f "python train.py")
if [ ! -z "$OLD_PIDS" ]; then
    echo "发现旧的训练进程:"
    ps aux | grep "python train.py" | grep -v grep
    read -p "是否终止这些进程? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pkill -f "python train.py"
        sleep 2
        echo "已停止旧进程"
    fi
fi

# 停止旧的缓存清理进程
echo ""
echo "检查旧的缓存清理进程..."
OLD_CLEANER=$(pgrep -f "auto_cache_cleaner.py")
if [ ! -z "$OLD_CLEANER" ]; then
    echo "停止旧的缓存清理进程..."
    pkill -f "auto_cache_cleaner.py"
    sleep 1
fi

# 清理一次缓存作为开始
if [ $HAS_ROOT -eq 1 ]; then
    echo ""
    echo "执行初始缓存清理..."
    sync
    echo 3 > /proc/sys/vm/drop_caches
    sleep 1
    echo "✓ 初始清理完成"
fi

# 启动缓存清理守护进程
echo ""
echo "启动缓存清理守护进程..."
if [ $HAS_ROOT -eq 1 ]; then
    nohup python3 auto_cache_cleaner.py > cache_cleaner.log 2>&1 &
    CLEANER_PID=$!
    echo "✓ 缓存清理进程已启动 (PID: $CLEANER_PID)"
else
    echo "⚠ 跳过缓存清理守护进程（需要root权限）"
    CLEANER_PID=""
fi

# 等待一下确保清理进程启动
sleep 2

# 启动训练
echo ""
echo "=================================================="
echo "启动训练进程..."
echo "=================================================="
python train.py --config $CONFIG --gpus $GPU

# 训练结束后的清理
echo ""
echo "训练结束，清理资源..."
if [ ! -z "$CLEANER_PID" ]; then
    kill $CLEANER_PID 2>/dev/null
    echo "✓ 已停止缓存清理进程"
fi

echo ""
echo "=================================================="
echo "所有任务完成"
echo "=================================================="

