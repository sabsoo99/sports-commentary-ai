#!/usr/bin/env python3
"""
视频处理器内存释放验证脚本 - Day 28
"""

import sys
import os
import time
import gc
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.memory_profiler import MemoryProfiler
from app.core.processors.enhanced_video_processor import EnhancedVideoProcessor
import torch

def test_memory_release():
    """测试处理视频后的内存释放情况"""
    profiler = MemoryProfiler(log_file="video_memory_log.json")
    
    # 快照1：初始状态
    profiler.take_snapshot("1_初始化")
    
    # 快照2：加载模型后
    print("\n🔄 加载视频处理器...")
    processor = EnhancedVideoProcessor(
        batch_size=10,
        use_action_recognition=True,
        device='mps' if torch.backends.mps.is_available() else 'cpu'
    )
    profiler.take_snapshot("2_模型加载后")
    
    # 快照3：处理视频前
    test_video = "data/basketball_finetune/val/bsb1_part011.mp4"
    if not os.path.exists(test_video):
        print(f"⚠️ 测试视频不存在: {test_video}")
        # 尝试找其他视频
        val_dir = "data/basketball_finetune/val"
        if os.path.exists(val_dir):
            videos = list(Path(val_dir).glob("*.mp4"))
            if videos:
                test_video = str(videos[0])
                print(f"✅ 找到替代视频: {test_video}")
    
    print(f"\n🎥 测试视频: {test_video}")
    profiler.take_snapshot("3_处理前")
    
    # 处理30帧视频
    print("\n🔄 开始处理视频 (30帧)...")
    result = processor.process_video_with_ai(
        video_path=test_video,
        video_task_id=9999,
        analysis_id=8888,
        max_frames=30
    )
    
    # 快照4：处理后（未清理）
    profiler.take_snapshot("4_处理后")
    
    # 手动清理
    print("\n🧹 手动清理...")
    del processor
    gc.collect()
    
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    
    # 快照5：清理后
    time.sleep(1)  # 给系统一点时间回收
    profiler.take_snapshot("5_清理后")
    
    # 保存结果
    results = profiler.save()
    
    # 打印分析
    print("\n" + "="*50)
    print("🔍 内存泄漏分析结果")
    print("="*50)
    
    leaks = results["leak_analysis"]
    print(f"\n📊 内存增长: {leaks['total_rss_growth_mb']:.2f} MB")
    print(f"  初始: {leaks['start_rss_mb']:.2f} MB")
    print(f"  最终: {leaks['end_rss_mb']:.2f} MB")
    print(f"  增长率: {leaks['growth_percent']:.1f}%")
    
    if leaks['memory_releases']:
        print(f"\n✅ 检测到内存释放:")
        for r in leaks['memory_releases']:
            print(f"  • {r['from_stage']} → {r['to_stage']}: 释放 {r['released_mb']:.2f} MB")
    
    # 判断是否通过
    if leaks['total_rss_growth_mb'] < 50:
        print("\n✅ 测试通过！内存增长在可接受范围 (<50MB)")
        return True
    else:
        print(f"\n❌ 测试失败！内存增长 {leaks['total_rss_growth_mb']:.2f}MB > 50MB")
        return False

if __name__ == "__main__":
    success = test_memory_release()
    sys.exit(0 if success else 1)
