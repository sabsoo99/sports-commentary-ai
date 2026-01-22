"""
完整视频处理流程测试
测试VideoProcessor的所有功能组合
"""
import sys
import os
import time
import cv2
import numpy as np
from pathlib import Path

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'backend'))

from app.core.processors.video_processor import VideoProcessor


class VideoPipelineTester:
    """视频处理流水线测试器"""
    
    def __init__(self):
        self.processor = VideoProcessor()
        self.test_results = {}
    
    def run_full_pipeline(self, video_path: str):
        """运行完整处理流程"""
        print("=" * 60)
        print("🚀 开始完整视频处理流程测试")
        print("=" * 60)
        
        if not os.path.exists(video_path):
            print(f"❌ 测试视频不存在: {video_path}")
            return False
        
        print(f"📽️  测试视频: {Path(video_path).name}")
        print(f"📁 路径: {video_path}")
        
        start_time = time.time()
        
        try:
            # === 步骤1：获取视频信息 ===
            print("\n1️⃣  步骤1: 获取视频信息")
            info = self.processor.get_video_info(video_path)
            
            print(f"   ✅ 分辨率: {info['width']}x{info['height']}")
            print(f"   ✅ 帧率: {info['fps']} FPS")
            print(f"   ✅ 时长: {info['duration_formatted']}")
            print(f"   ✅ 总帧数: {info['total_frames']}")
            
            self.test_results['video_info'] = info
            
            # === 步骤2：加载视频 ===
            print("\n2️⃣  步骤2: 加载视频")
            cap = self.processor.load_video(video_path)
            
            # 测试读取第一帧
            ret, first_frame = cap.read()
            if ret:
                print(f"   ✅ 成功读取第一帧")
                print(f"      帧形状: {first_frame.shape}")
                print(f"      数据类型: {first_frame.dtype}")
            else:
                print("   ❌ 无法读取帧")
                return False
            
            cap.release()
            
            # === 步骤3：提取关键帧 ===
            print("\n3️⃣  步骤3: 提取关键帧")
            
            # 创建输出目录
            output_dir = os.path.join("data", "processed", "pipeline_test")
            os.makedirs(output_dir, exist_ok=True)
            
            print(f"   📁 输出目录: {output_dir}")
            
            # 提取帧（小规模测试）
            frames = self.processor.extract_frames(
                video_path=video_path,
                output_dir=output_dir,
                interval=max(1, info['total_frames'] // 20),  # 提取约20帧
                max_frames=20
            )
            
            print(f"   ✅ 成功提取 {len(frames)} 帧")
            
            # 显示前3帧信息
            for i, frame_info in enumerate(frames[:3]):
                print(f"      帧{i+1}: #{frame_info['frame_index']} "
                      f"({frame_info['timestamp']}s)")
            
            self.test_results['extracted_frames'] = frames
            
            # === 步骤4：验证输出质量 ===
            print("\n4️⃣  步骤4: 验证输出质量")
            self._validate_output_quality(frames)
            
            # === 步骤5：性能统计 ===
            print("\n5️⃣  步骤5: 性能统计")
            self._calculate_performance(start_time, info, frames)
            
            # === 总结 ===
            print("\n" + "=" * 60)
            print("🎉 完整流程测试完成!")
            print("=" * 60)
            
            return True
            
        except Exception as e:
            print(f"\n❌ 测试失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _validate_output_quality(self, frames):
        """验证输出帧质量"""
        valid_frames = 0
        total_size = 0
        
        for frame_info in frames:
            filepath = frame_info['filepath']
            
            if os.path.exists(filepath):
                # 检查文件大小
                file_size = os.path.getsize(filepath)
                if file_size > 0:
                    valid_frames += 1
                    total_size += file_size
                    
                    # 检查是否可以读取图像
                    img = cv2.imread(filepath)
                    if img is not None:
                        frame_info['valid'] = True
                        frame_info['file_size_kb'] = file_size / 1024
                        frame_info['img_shape'] = img.shape
                    else:
                        frame_info['valid'] = False
                else:
                    frame_info['valid'] = False
            else:
                frame_info['valid'] = False
        
        valid_ratio = valid_frames / len(frames) * 100 if frames else 0
        
        print(f"   ✅ 有效帧数: {valid_frames}/{len(frames)} ({valid_ratio:.1f}%)")
        print(f"   📊 总输出大小: {total_size/1024:.1f} KB")
        print(f"   📊 平均每帧: {total_size/valid_frames/1024:.1f} KB" if valid_frames > 0 else "")
    
    def _calculate_performance(self, start_time, video_info, frames):
        """计算性能指标"""
        end_time = time.time()
        processing_time = end_time - start_time
        
        # 计算处理速度
        fps_processed = len(frames) / processing_time if processing_time > 0 else 0
        real_time_factor = video_info['duration_seconds'] / processing_time if processing_time > 0 else 0
        
        print(f"   ⏱️  总处理时间: {processing_time:.2f}秒")
        print(f"   🚀 处理速度: {fps_processed:.1f} 帧/秒")
        print(f"   ⚡ 实时因子: {real_time_factor:.2f}x")
        
        if real_time_factor > 1:
            print(f"      性能良好，快于实时播放")
        else:
            print(f"      需要优化，慢于实时播放")
    
    def generate_report(self):
        """生成测试报告"""
        if not self.test_results:
            return
        
        report_path = os.path.join("data", "processed", "pipeline_test", "test_report.txt")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("📊 视频处理流水线测试报告\n")
            f.write("=" * 60 + "\n\n")
            
            if 'video_info' in self.test_results:
                info = self.test_results['video_info']
                f.write("1. 视频信息:\n")
                for key, value in info.items():
                    f.write(f"   {key}: {value}\n")
                f.write("\n")
            
            if 'extracted_frames' in self.test_results:
                frames = self.test_results['extracted_frames']
                f.write(f"2. 帧提取结果 ({len(frames)} 帧):\n")
                
                valid_count = sum(1 for frame in frames if frame.get('valid', False))
                f.write(f"   有效帧数: {valid_count}/{len(frames)}\n\n")
                
                f.write("   前10帧详情:\n")
                for i, frame in enumerate(frames[:10]):
                    status = "✅" if frame.get('valid', False) else "❌"
                    f.write(f"   {status} 帧{i+1}: #{frame['frame_index']} "
                           f"({frame['timestamp']}s) - {frame['filename']}\n")
        
        print(f"📄 测试报告已生成: {report_path}")


def main():
    """主函数"""
    print("🎯 视频处理流水线完整性测试")
    print("测试VideoProcessor的端到端功能\n")
    
    # 查找测试视频
    video_dir = Path("data/videos")
    videos = list(video_dir.glob("*.mp4"))
    
    if not videos:
        print("❌ 没有找到测试视频")
        print(f"请在 {video_dir} 目录下放置测试视频")
        return
    
    test_video = str(videos[0])
    
    # 创建测试器
    tester = VideoPipelineTester()
    
    # 运行测试
    success = tester.run_full_pipeline(test_video)
    
    if success:
        # 生成报告
        tester.generate_report()
        
        print("\n✅ 测试总结:")
        print("   1. 视频信息获取 ✓")
        print("   2. 视频加载 ✓")
        print("   3. 帧提取 ✓")
        print("   4. 输出质量验证 ✓")
        print("   5. 性能评估 ✓")
        
        print("\n🎉 Day 5 视频预处理模块完成!")
        print("下一步: 集成到FastAPI后端 (Day 6)")
    else:
        print("\n❌ 测试失败，需要检查问题")


if __name__ == "__main__":
    main()