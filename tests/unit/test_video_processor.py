#!/usr/bin/env python3
"""
VideoProcessor综合测试
包含：环境测试 + 功能测试
"""
import sys
import os
import cv2
import numpy as np
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from backend.app.core.processors.video_processor import VideoProcessor


class TestVideoProcessor:
    """VideoProcessor综合测试类"""
    
    def setup_method(self):
        """每个测试方法前执行"""
        self.processor = VideoProcessor()
        print("🎬 创建VideoProcessor实例")
    
    # ========== 第一部分：环境测试 ==========
    
    def test_environment(self):
        """测试1：环境检查（原来的test_video功能）"""
        print("\n🧪 开始环境测试...")
        
        # 1.1 检查OpenCV
        print("  1. 检查OpenCV...")
        assert cv2.__version__ is not None
        print(f"     ✅ OpenCV版本: {cv2.__version__}")
        
        # 1.2 检查NumPy
        print("  2. 检查NumPy...")
        assert np.__version__ is not None
        print(f"     ✅ NumPy版本: {np.__version__}")
        
        # 1.3 检查项目结构
        print("  3. 检查项目结构...")
        assert os.path.exists("backend/app/core/processors/video_processor.py")
        print("     ✅ video_processor.py存在")
        
        assert os.path.exists("data/videos")
        print("     ✅ data/videos目录存在")
        
        # 1.4 检查测试视频
        print("  4. 检查测试视频...")
        video_dir = Path("data/videos")
        videos = list(video_dir.glob("*.mp4"))
        
        if videos:
            print(f"     ✅ 找到 {len(videos)} 个测试视频")
            for video in videos[:3]:  # 显示前3个
                print(f"       - {video.name}")
        else:
            print("     ⚠️  没有找到测试视频，部分测试将跳过")
        
        print("✅ 环境测试通过")
    
    # ========== 第二部分：功能测试 ==========
    
    def test_video_info_basic(self):
        """测试2：获取视频基本信息"""
        print("\n🧪 测试视频信息获取...")
        
        test_video = self._get_test_video()
        if not test_video:
            print("  ⚠️  跳过：没有测试视频")
            return
        
        try:
            info = self.processor.get_video_info(test_video)
            
            # 验证返回的数据结构
            required_keys = ["width", "height", "fps", "total_frames", "duration_seconds"]
            for key in required_keys:
                assert key in info, f"缺少必要字段: {key}"
            
            print(f"  ✅ 视频信息获取成功")
            print(f"     分辨率: {info['width']}x{info['height']}")
            print(f"     帧率: {info['fps']} FPS")
            print(f"     总帧数: {info['total_frames']}")
            print(f"     时长: {info['duration_formatted']}")
            
        except Exception as e:
            print(f"  ❌ 视频信息获取失败: {e}")
            raise
    
    def test_video_info_error_handling(self):
        """测试3：错误处理测试"""
        print("\n🧪 测试错误处理...")
        
        # 测试不存在的文件
        try:
            self.processor.get_video_info("non_existent_video_12345.mp4")
            assert False, "应该抛出FileNotFoundError"
        except FileNotFoundError:
            print("  ✅ 文件不存在错误处理正确")
        except Exception as e:
            print(f"  ❌ 错误类型不正确: {type(e).__name__}")
            raise
        
        # 测试无效的视频文件（创建一个空文件测试）
        temp_file = "temp_invalid.mp4"
        with open(temp_file, "w") as f:
            f.write("这不是一个视频文件")
        
        try:
            self.processor.get_video_info(temp_file)
            assert False, "应该抛出ValueError"
        except ValueError:
            print("  ✅ 无效视频文件错误处理正确")
        except Exception as e:
            print(f"  ❌ 错误类型不正确: {type(e).__name__}")
            raise
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def test_method_existence(self):
        """测试4：检查必要的方法是否存在"""
        print("\n🧪 检查必要的方法...")
        
        required_methods = [
            "get_video_info",
            # 未来需要的方法（先检查是否存在）
            "load_video",
            "extract_frames",
            "save_frame"
        ]
        
        for method in required_methods:
            if hasattr(self.processor, method):
                print(f"  ✅ {method}() 方法存在")
            else:
                print(f"  ⚠️  {method}() 方法尚未实现")
    def test_load_video_basic(self):
        """测试5：load_video基本功能"""
        print("\n🧪 测试load_video方法...")
        
        test_video = self._get_test_video()
        if not test_video:
            print("  ⚠️  跳过：没有测试视频")
            return
        
        try:
            # 检查方法是否存在
            if not hasattr(self.processor, 'load_video'):
                print("  ⚠️  load_video方法不存在，跳过测试")
                return
            
            # 测试正常加载
            cap = self.processor.load_video(test_video)
            assert cap is not None
            assert cap.isOpened()
            
            # 检查是否能读取帧
            ret, frame = cap.read()
            assert ret, "应该能读取到帧"
            assert frame is not None
            assert isinstance(frame, np.ndarray)
            
            # 释放资源
            cap.release()
            
            print(f"  ✅ load_video测试通过")
            print(f"     第一帧形状: {frame.shape}")
            print(f"     数据类型: {frame.dtype}")
            
        except Exception as e:
            print(f"  ❌ load_video测试失败: {e}")
            raise
    
    def test_load_video_error_handling(self):
        """测试6：load_video错误处理"""
        print("\n🧪 测试load_video错误处理...")
        
        try:
            # 检查方法是否存在
            if not hasattr(self.processor, 'load_video'):
                print("  ⚠️  load_video方法不存在，跳过测试")
                return
            
            # 测试不存在的文件
            try:
                self.processor.load_video("non_existent_video_99999.mp4")
                assert False, "应该抛出FileNotFoundError"
            except FileNotFoundError:
                print("  ✅ 文件不存在错误处理正确")
            
            # 测试无效文件
            temp_file = "temp_broken.mp4"
            with open(temp_file, "wb") as f:
                f.write(b"broken video data")
            
            try:
                self.processor.load_video(temp_file)
                assert False, "应该抛出ValueError"
            except ValueError:
                print("  ✅ 无效视频文件错误处理正确")
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    
        except Exception as e:
            print(f"  ❌ load_video错误处理测试失败: {e}")
            raise

    def test_extract_frames_basic(self):
        """测试7：extract_frames基本功能"""
        print("\n🧪 测试extract_frames方法...")
        
        test_video = self._get_test_video()
        if not test_video:
            print("  ⚠️  跳过：没有测试视频")
            return
        
        try:
            # 检查方法是否存在
            if not hasattr(self.processor, 'extract_frames'):
                print("  ⚠️  extract_frames方法不存在，跳过测试")
                return
            
            # 创建临时输出目录
            import tempfile
            temp_dir = tempfile.mkdtemp(prefix="frame_test_")
            
            # 测试提取帧（小规模，避免耗时过长）
            frames = self.processor.extract_frames(
                video_path=test_video,
                output_dir=temp_dir,
                interval=60,  # 每60帧提取1帧，加快测试速度
                max_frames=5   # 最多提取5帧
            )
            
            # 验证结果
            assert frames is not None
            assert isinstance(frames, list)
            assert len(frames) > 0
            assert len(frames) <= 5
            
            # 检查每帧的信息
            for frame_info in frames:
                required_keys = ["frame_index", "timestamp", "filepath", "filename"]
                for key in required_keys:
                    assert key in frame_info, f"帧信息缺少字段: {key}"
                
                # 检查文件是否实际存在
                assert os.path.exists(frame_info["filepath"]), f"帧文件不存在: {frame_info['filepath']}"
                
                # 检查文件大小（应该大于0）
                file_size = os.path.getsize(frame_info["filepath"])
                assert file_size > 0, f"帧文件为空: {frame_info['filepath']}"
            
            print(f"  ✅ extract_frames测试通过")
            print(f"     提取了 {len(frames)} 帧")
            print(f"     第一帧信息: 帧号={frames[0]['frame_index']}, 时间={frames[0]['timestamp']}s")
            
            # 清理临时文件
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
            
        except Exception as e:
            print(f"  ❌ extract_frames测试失败: {e}")
            # 清理临时文件
            if 'temp_dir' in locals():
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise
    
    def test_save_frame_method(self):
        """测试8：save_frame方法存在性检查"""
        print("\n🧪 检查save_frame方法...")
        
        if hasattr(self.processor, 'save_frame'):
            print("  ✅ save_frame方法存在")
            
            # 简单测试：创建一个测试图像并保存
            import tempfile
            temp_file = os.path.join(tempfile.gettempdir(), "test_save_frame.jpg")
            
            # 创建测试图像
            test_image = np.zeros((100, 100, 3), dtype=np.uint8)
            test_image[25:75, 25:75] = [255, 0, 0]  # 红色方块
            
            try:
                success = self.processor.save_frame(test_image, temp_file)
                if success and os.path.exists(temp_file):
                    print("  ✅ save_frame功能正常")
                    os.remove(temp_file)
                else:
                    print("  ⚠️  save_frame可能有问题")
            except Exception as e:
                print(f"  ⚠️  save_frame执行出错: {e}")
        else:
            print("  ⚠️  save_frame方法尚未实现")
    
    # ========== 辅助方法 ==========
    
    def _get_test_video(self):
        """获取测试视频路径"""
        video_dir = Path("data/videos")
        videos = list(video_dir.glob("*.mp4"))
        
        if videos:
            return str(videos[0])
        return None


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("🎯 VideoProcessor 综合测试")
    print("=" * 60)
    
    tester = TestVideoProcessor()
    tester.setup_method()
    
    # 运行所有测试
    tests = [
        tester.test_environment,
        tester.test_method_existence,
        tester.test_video_info_basic,
        tester.test_video_info_error_handling,
        tester.test_load_video_basic,
        tester.test_load_video_error_handling,
        tester.test_extract_frames_basic,  # 新增
        tester.test_save_frame_method,     # 新增
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ 测试失败: {e}")
            failed += 1
        except Exception as e:
            if "跳过" in str(e) or "没有测试视频" in str(e):
                skipped += 1
            else:
                print(f"\n❌ 测试异常: {e}")
                failed += 1
    
    # 输出总结
    print("\n" + "=" * 60)
    print("📊 测试总结")
    print("=" * 60)
    print(f"✅ 通过: {passed}")
    print(f"❌ 失败: {failed}")
    print(f"⚠️  跳过: {skipped}")
    print(f"📈 总计: {passed + failed + skipped}")
    
    if failed == 0:
        print("\n🎉 所有测试通过！")
        return True
    else:
        print(f"\n🔧 有 {failed} 个测试失败，需要修复")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)