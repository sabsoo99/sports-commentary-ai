#!/usr/bin/env python3
"""
内存监控工具 - Day 28 内存释放验证
"""

import psutil
import time
import os
import sys
from datetime import datetime
from typing import Dict, List
import json

class MemoryProfiler:
    def __init__(self, log_file: str = "memory_log.json"):
        self.log_file = log_file
        self.snapshots: List[Dict] = []
        self.process = psutil.Process(os.getpid())
        
    def take_snapshot(self, stage: str) -> Dict:
        """记录当前内存状态"""
        mem_info = self.process.memory_info()
        system_mem = psutil.virtual_memory()
        
        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "stage": stage,
            "rss_mb": mem_info.rss / 1024 / 1024,  # 物理内存
            "vms_mb": mem_info.vms / 1024 / 1024,  # 虚拟内存
            "percent": self.process.memory_percent(),
            "system_available_mb": system_mem.available / 1024 / 1024,
            "system_percent": system_mem.percent
        }
        
        self.snapshots.append(snapshot)
        self._print_snapshot(snapshot)
        return snapshot
    
    def _print_snapshot(self, snapshot: Dict):
        """打印内存快照"""
        print(f"\n📊 [{snapshot['stage']}]")
        print(f"  RSS: {snapshot['rss_mb']:.2f} MB")
        print(f"  VMS: {snapshot['vms_mb']:.2f} MB")
        print(f"  进程内存占比: {snapshot['percent']:.1f}%")
        print(f"  系统可用: {snapshot['system_available_mb']:.2f} MB")
        
    def calculate_leaks(self) -> Dict:
        """计算内存泄漏"""
        if len(self.snapshots) < 2:
            return {}
        
        first = self.snapshots[0]
        last = self.snapshots[-1]
        
        leaks = {
            "total_rss_growth_mb": last["rss_mb"] - first["rss_mb"],
            "total_vms_growth_mb": last["vms_mb"] - first["vms_mb"],
            "start_rss_mb": first["rss_mb"],
            "end_rss_mb": last["rss_mb"],
            "growth_percent": ((last["rss_mb"] - first["rss_mb"]) / first["rss_mb"]) * 100 if first["rss_mb"] > 0 else 0
        }
        
        # 检查阶段性释放
        releases = []
        for i in range(1, len(self.snapshots)):
            prev = self.snapshots[i-1]
            curr = self.snapshots[i]
            diff = curr["rss_mb"] - prev["rss_mb"]
            if diff < -5:  # 释放超过5MB
                releases.append({
                    "from_stage": prev["stage"],
                    "to_stage": curr["stage"],
                    "released_mb": -diff
                })
        
        leaks["memory_releases"] = releases
        
        return leaks
    
    def save(self):
        """保存日志"""
        result = {
            "snapshots": self.snapshots,
            "leak_analysis": self.calculate_leaks()
        }
        
        with open(self.log_file, "w") as f:
            json.dump(result, f, indent=2)
        
        print(f"\n💾 日志已保存到: {self.log_file}")
        return result
    
    def plot(self):
        """简单打印内存变化趋势"""
        if len(self.snapshots) < 2:
            return
        
        print("\n📈 内存变化趋势:")
        for i, s in enumerate(self.snapshots):
            bar_len = int(s['rss_mb'] / 10)
            bar = '█' * bar_len
            print(f"{i:2d} [{s['stage'][:20]:20}] {s['rss_mb']:6.1f} MB |{bar}")


def main():
    """测试内存监控器"""
    profiler = MemoryProfiler()
    
    profiler.take_snapshot("初始化")
    
    # 模拟一些内存操作
    data = [bytearray(1024 * 1024) for _ in range(10)]  # 分配10MB
    profiler.take_snapshot("分配10MB")
    
    del data
    import gc
    gc.collect()
    profiler.take_snapshot("释放后")
    
    results = profiler.save()
    print("\n🔍 泄漏分析:", json.dumps(results["leak_analysis"], indent=2))

if __name__ == "__main__":
    main()
