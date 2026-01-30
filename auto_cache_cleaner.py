#!/usr/bin/env python3
"""
自动缓存清理守护进程
定期清理系统缓存，防止训练变慢
"""
import os
import time
import subprocess
import psutil
import logging
from datetime import datetime

# 配置
CHECK_INTERVAL = 300  # 检查间隔（秒），5分钟
CACHE_THRESHOLD = 30  # 缓存占用超过80%时清理
FORCE_CLEAN_INTERVAL = 3600  # 强制清理间隔（秒），1小时

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cache_cleaner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def get_memory_info():
    """获取内存使用信息"""
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    
    # 计算缓存占用百分比
    cached_gb = mem.cached / (1024**3)
    total_gb = mem.total / (1024**3)
    cache_percent = (mem.cached / mem.total) * 100
    
    return {
        'total_gb': total_gb,
        'cached_gb': cached_gb,
        'cache_percent': cache_percent,
        'available_gb': mem.available / (1024**3),
        'used_percent': mem.percent,
        'swap_percent': swap.percent
    }

def clean_system_cache():
    """清理系统缓存"""
    try:
        logger.info("开始清理系统缓存...")
        before = get_memory_info()
        
        # 同步文件系统
        subprocess.run(['sync'], check=True)
        time.sleep(1)
        
        # 清理页面缓存、目录项和inode缓存
        # echo 3 > /proc/sys/vm/drop_caches
        with open('/proc/sys/vm/drop_caches', 'w') as f:
            f.write('3\n')
        
        time.sleep(2)
        after = get_memory_info()
        
        freed_gb = before['cached_gb'] - after['cached_gb']
        logger.info(f"缓存清理完成！释放了 {freed_gb:.2f} GB")
        logger.info(f"清理前: {before['cached_gb']:.2f}GB ({before['cache_percent']:.1f}%)")
        logger.info(f"清理后: {after['cached_gb']:.2f}GB ({after['cache_percent']:.1f}%)")
        
        return True
    except PermissionError:
        logger.error("权限不足！请使用 sudo 运行此脚本")
        return False
    except Exception as e:
        logger.error(f"清理缓存失败: {e}")
        return False

def check_training_processes():
    """检查是否有训练进程在运行"""
    count = 0
    for proc in psutil.process_iter(['name', 'cmdline']):
        try:
            cmdline = proc.info['cmdline']
            if cmdline and 'python' in cmdline[0] and 'train.py' in ' '.join(cmdline):
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return count

def main():
    """主循环"""
    logger.info("="*60)
    logger.info("缓存清理守护进程启动")
    logger.info(f"检查间隔: {CHECK_INTERVAL}秒")
    logger.info(f"缓存阈值: {CACHE_THRESHOLD}%")
    logger.info(f"强制清理间隔: {FORCE_CLEAN_INTERVAL}秒")
    logger.info("="*60)
    
    last_force_clean = time.time()
    
    while True:
        try:
            # 检查训练进程
            training_count = check_training_processes()
            if training_count == 0:
                logger.warning("未检测到训练进程，继续监控...")
            else:
                logger.info(f"检测到 {training_count} 个训练进程正在运行")
            
            # 获取内存信息
            mem_info = get_memory_info()
            logger.info(
                f"内存状态: 总量={mem_info['total_gb']:.1f}GB, "
                f"缓存={mem_info['cached_gb']:.1f}GB ({mem_info['cache_percent']:.1f}%), "
                f"可用={mem_info['available_gb']:.1f}GB, "
                f"使用率={mem_info['used_percent']:.1f}%"
            )
            
            # 判断是否需要清理
            should_clean = False
            reason = ""
            
            if mem_info['cache_percent'] >= CACHE_THRESHOLD:
                should_clean = True
                reason = f"缓存占用达到 {mem_info['cache_percent']:.1f}% (阈值 {CACHE_THRESHOLD}%)"
            elif time.time() - last_force_clean >= FORCE_CLEAN_INTERVAL:
                should_clean = True
                reason = "达到强制清理时间间隔"
            elif mem_info['available_gb'] < 10:
                should_clean = True
                reason = f"可用内存不足 ({mem_info['available_gb']:.1f}GB)"
            
            if should_clean and training_count > 0:
                logger.warning(f"触发清理条件: {reason}")
                if clean_system_cache():
                    last_force_clean = time.time()
            
            # 等待下次检查
            time.sleep(CHECK_INTERVAL)
            
        except KeyboardInterrupt:
            logger.info("收到中断信号，退出...")
            break
        except Exception as e:
            logger.error(f"发生错误: {e}", exc_info=True)
            time.sleep(60)  # 出错后等待1分钟再继续

if __name__ == '__main__':
    main()

