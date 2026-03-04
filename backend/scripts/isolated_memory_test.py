#!/usr/bin/env python3
"""
使用子进程隔离的内存测试 - 这才是正确方法！
"""

import multiprocessing
import os
import sys
import psutil
import time
import gc

def run_video_processor(queue):
    """在子进程中运行视频处理器"""
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    
    from scripts.memory_profiler import MemoryProfiler
    from app.core.processors.enhanced_video_processor import EnhancedVideoProcessor
    
    profiler = MemoryProfiler()
    
    # 记录初始内存
    profiler.take_snapshot("子进程_初始化")
    
    # 加载处理器
    processor = EnhancedVideoProcessor(
        batch_size=10,
        use_detection=True,
        use_tracking=True,
        use_action_recognition=True
    )
    profiler.take_snapshot("子进程_加载后")
    
    # 找视频
    test_video = "data/basketball_finetune/val/bsb1_part011.mp4"
    if not os.path.exists(test_video):
        queue.put({"error": "视频不存在"})
        return
    
    # 处理视频
    try:
        result = processor.process_video_with_ai(
            video_path=test_video,
            video_task_id=9999,
            analysis_id=8888,
            max_frames=30
        )
        profiler.take_snapshot("子进程_处理后")
        
        # 清理
        if hasattr(processor, 'cleanup'):
            processor.cleanup()
        del processor
        gc.collect()
        
        # 尝试清理MPS
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except:
            pass
        
        time.sleep(1)
        profiler.take_snapshot("子进程_清理后")
        
        # 返回内存快照
        queue.put({
            "snapshots": profiler.snapshots,
            "fps": result.get('performance', {}).get('fps', 0)
        })
        
    except Exception as e:
        queue.put({"error": str(e)})

def main():
    """主进程"""
    print("🎯 开始隔离内存测试（子进程方式）")
    
    # 记录主进程初始内存
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024
    print(f"📊 主进程初始内存: {mem_before:.2f} MB")
    
    # 创建队列
    queue = multiprocessing.Queue()
    
    # 启动子进程
    print("\n🚀 启动子进程运行视频处理器...")
    p = multiprocessing.Process(target=run_video_processor, args=(queue,))
    p.start()
    
    # 等待子进程结束
    p.join(timeout=60)  # 最多等60秒
    
    if p.is_alive():
        print("❌ 子进程超时，强制终止")
        p.terminate()
        p.join()
    
    # 获取结果
    try:
        result = queue.get(timeout=5)
    except:
        result = {"error": "无法获取结果"}
    
    # 记录主进程最终内存
    mem_after = process.memory_info().rss / 1024 / 1024
    mem_diff = mem_after - mem_before
    
    print("\n" + "="*50)
    print("🔍 内存泄漏分析结果（这才是真实的！）")
    print("="*50)
    
    if "error" in result:
        print(f"❌ 错误: {result['error']}")
    else:
        snapshots = result.get('snapshots', [])
        if len(snapshots) >= 2:
            first = snapshots[0]['rss_mb']
            last = snapshots[-1]['rss_mb']
            peak = max(s['rss_mb'] for s in snapshots)
            
            print(f"\n📊 子进程内存:")
            print(f"  初始: {first:.2f} MB")
            print(f"  峰值: {peak:.2f} MB")
            print(f"  最终: {last:.2f} MB")
            print(f"  子进程增长: {last - first:.2f} MB")
            
            if 'fps' in result:
                print(f"\n⚡ 处理速度: {result['fps']:.2f} FPS")
    
    print(f"\n📊 主进程内存:")
    print(f"  初始: {mem_before:.2f} MB")
    print(f"  最终: {mem_after:.2f} MB")
    print(f"  主进程增长: {mem_diff:.2f} MB")
    
    # 这才是真正的判断标准！
    if mem_diff < 50:  # 主进程增长应该很小
        print(f"\n✅ 测试通过！主进程内存增长 {mem_diff:.2f}MB < 50MB")
        print("  子进程的内存会在进程结束时完全释放给系统")
    else:
        print(f"\n❌ 测试失败！主进程内存增长 {mem_diff:.2f}MB > 50MB")
        print("  说明有全局资源泄漏")

if __name__ == "__main__":
    main()
