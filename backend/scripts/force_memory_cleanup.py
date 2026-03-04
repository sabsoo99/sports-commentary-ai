#!/usr/bin/env python3
"""
强制内存清理脚本 - 在测试后彻底释放所有资源
"""

import os
import sys
import gc
import psutil
import time
import torch
import importlib

def force_cleanup():
    """强制清理所有可能的内存占用"""
    
    process = psutil.Process(os.getpid())
    before = process.memory_info().rss / 1024 / 1024
    print(f"📊 清理前内存: {before:.2f} MB")
    
    # 1. 强制垃圾回收
    print("\n🔄 强制垃圾回收...")
    gc.collect()
    gc.collect(2)  # 完整回收
    
    # 2. 清理MPS缓存
    if torch.backends.mps.is_available():
        print("🔄 清理MPS缓存...")
        torch.mps.empty_cache()
        torch.mps.synchronize()
    
    # 3. 卸载所有模块（除了核心模块）
    print("\n🔄 卸载非核心模块...")
    core_modules = {'sys', 'os', 'gc', 'psutil', 'torch', '__main__'}
    modules_to_unload = []
    
    for name, module in list(sys.modules.items()):
        if name.startswith('app.') and name not in core_modules:
            modules_to_unload.append(name)
    
    for name in modules_to_unload:
        try:
            del sys.modules[name]
        except:
            pass
    
    print(f"   已卸载 {len(modules_to_unload)} 个模块")
    
    # 4. 再次垃圾回收
    gc.collect()
    
    # 5. 等待系统回收
    time.sleep(2)
    
    after = process.memory_info().rss / 1024 / 1024
    freed = before - after
    print(f"\n📊 清理后内存: {after:.2f} MB")
    print(f"✅ 释放内存: {freed:.2f} MB")
    
    return freed

if __name__ == "__main__":
    freed = force_cleanup()
    print(f"\n🎯 总共释放: {freed:.2f} MB")
