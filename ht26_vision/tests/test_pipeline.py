"""
管线测试脚本

测试视觉处理管线的各个模块是否能正常加载和运行。
由于模型文件可能不存在，测试会跳过模型加载失败的模块。
"""

import time
import sys
from pathlib import Path

import numpy as np

# 确保能导入 ht26_vision
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ht26_vision.config import print_config, check_model_files
from ht26_vision.types import NeuralOutput


def test_types():
    """测试数据类型"""
    print("\n" + "=" * 60)
    print("测试数据类型")
    print("=" * 60)

    from ht26_vision.types import ObstaclePolarFrame, EgoMotion, PointCloud

    obs = ObstaclePolarFrame.empty(num_bins=72, max_depth=15.0)
    assert obs.depths.shape == (72,)
    assert obs.angles.shape == (72,)
    print(f"✅ ObstaclePolarFrame: bins={len(obs.depths)}")

    motion = EgoMotion.identity()
    assert motion.rotation.shape == (3, 3)
    print(f"✅ EgoMotion: {motion}")

    points = np.random.randn(100, 3).astype(np.float32)
    pc = PointCloud(points=points)
    assert pc.n_points == 100
    pc_down = pc.voxel_downsample(0.1)
    print(f"✅ PointCloud: {pc.n_points} -> {pc_down.n_points} (downsampled)")


def test_config():
    """测试配置"""
    print("\n" + "=" * 60)
    print("测试配置")
    print("=" * 60)

    print_config()
    status = check_model_files()
    print(f"\n模型文件状态: {status}")


def test_trigger_capture():
    """测试触发式捕获（不连接网络）"""
    print("\n" + "=" * 60)
    print("测试触发式捕获")
    print("=" * 60)

    from ht26_vision.receiver import DualCameraTriggerCapture

    capture = DualCameraTriggerCapture()
    status = capture.get_status()
    print(f"✅ DualCameraTriggerCapture 创建成功")
    print(f"   摄像头: {list(capture.captures.keys())}")
    print(f"   状态: {status}")


def test_unet_framework():
    """测试 U-Net 框架"""
    print("\n" + "=" * 60)
    print("测试 U-Net 框架")
    print("=" * 60)

    from ht26_vision.neural import UNetSegmenter

    # 无权重模式（fallback 到聚类）
    segmenter = UNetSegmenter(fallback_to_clustering=True)
    status = segmenter.get_status()
    print(f"✅ UNetSegmenter 创建成功")
    print(f"   状态: {status}")

    # 测试分割接口
    points = np.random.rand(30, 2) * np.array([320, 240])
    flow = np.random.randn(30, 2) * 2
    labels, info = segmenter.segment(points, flow)
    print(f"✅ 分割接口调用成功")
    print(f"   标签数: {len(labels)}, 段数: {len(info)}")


def test_neural_modules():
    """测试神经网络模块"""
    print("\n" + "=" * 60)
    print("测试神经网络模块")
    print("=" * 60)

    try:
        from ht26_vision.neural import NeuralPerception

        perception = NeuralPerception()
        status = perception.get_status()
        print(f"✅ NeuralPerception 初始化成功")
        print(f"   状态: {status}")

        h, w = 240, 320
        frame1 = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        frame2 = np.roll(frame1, shift=2, axis=1)
        cv2_rect = lambda img, x, y: None
        try:
            import cv2
            cv2.rectangle(frame1, (50, 50), (100, 100), (255, 0, 0), -1)
            cv2.rectangle(frame2, (52, 50), (102, 100), (255, 0, 0), -1)
        except ImportError:
            pass

        output = perception.process_pair(frame1, frame2)
        print(f"✅ 处理测试帧成功")
        print(f"   帧索引: {output.frame_idx}")
        print(f"   分辨率: {output.input_resolution}")
        print(f"   特征点数: {output.feature_points.get('n_features', 0)}")
        print(f"   置信度: {output.quality_metrics.get('overall_confidence', 0):.3f}")
        print(f"   警告: {output.quality_metrics.get('warnings', [])}")

    except Exception as e:
        print(f"⚠️ NeuralPerception 测试跳过: {e}")
        import traceback
        traceback.print_exc()
        return None

    return output


def test_vision_modules(neural_output: NeuralOutput = None):
    """测试视觉处理模块"""
    print("\n" + "=" * 60)
    print("测试视觉处理模块")
    print("=" * 60)

    if neural_output is None:
        from ht26_vision.types import NeuralOutput
        neural_output = NeuralOutput(
            frame_idx=1,
            input_resolution=(320, 240),
        )
        depth = np.ones((240, 320), dtype=np.float32) * 5.0
        depth[100:140, 140:180] = 1.5
        neural_output.depth_maps = {
            "depth_t": depth,
            "depth_t_plus_1": depth.copy(),
            "depth_confidence": 0.8,
        }
        neural_output.feature_points = {
            "points_t": np.random.rand(50, 2) * np.array([320, 240]),
            "points_t_plus_1": np.random.rand(50, 2) * np.array([320, 240]),
            "flow_vectors": np.random.randn(50, 2) * 2,
            "n_features": 50,
        }
        neural_output.segmentation = {
            "labels": np.zeros(50, dtype=int),
            "segments": {},
            "n_segments": 1,
        }
        neural_output.quality_metrics = {
            "overall_confidence": 0.6,
            "warnings": [],
        }

    from ht26_vision.vision import ObstacleProcessor

    processor = ObstacleProcessor()
    obstacle = processor.process(neural_output)
    print(f"✅ ObstacleProcessor")
    print(f"   最近障碍物: {obstacle.closest_depth:.2f}m @ {obstacle.closest_angle:.1f}°")
    print(f"   覆盖比例: {obstacle.coverage_ratio:.2f}")

    from ht26_vision.vision import PointCloudBuilder

    builder = PointCloudBuilder()
    pc = builder.build(neural_output)
    print(f"✅ PointCloudBuilder")
    print(f"   点数: {pc.n_points}")

    from ht26_vision.vision import MotionEstimator

    estimator = MotionEstimator()
    motion = estimator.estimate(neural_output)
    print(f"✅ MotionEstimator")
    print(f"   运动: {motion}")

    return obstacle, pc, motion


def test_fusion():
    """测试双摄像头融合"""
    print("\n" + "=" * 60)
    print("测试双摄像头融合")
    print("=" * 60)

    from ht26_vision.vision import DualCameraFusion
    from ht26_vision.types import VisualState, ObstaclePolarFrame, EgoMotion

    fusion = DualCameraFusion()

    front_obs = ObstaclePolarFrame.empty(num_bins=72, max_depth=15.0)
    front_obs.depths[:36] = np.linspace(10, 2, 36)
    front_obs.depths[36:] = 15.0
    front_state = VisualState(
        camera_name="front",
        obstacle_frame=front_obs,
        ego_motion=EgoMotion(translation=np.array([0.1, 0, 0]), confidence=0.7),
    )

    back_obs = ObstaclePolarFrame.empty(num_bins=72, max_depth=15.0)
    back_obs.depths[:36] = 15.0
    back_obs.depths[36:] = np.linspace(10, 3, 36)
    back_state = VisualState(
        camera_name="back",
        obstacle_frame=back_obs,
        ego_motion=EgoMotion(translation=np.array([0.05, 0, 0]), confidence=0.5),
    )

    result = fusion.fuse(front_state, back_state)
    print(f"✅ DualCameraFusion")
    print(f"   融合后最近障碍物: {result.fused_obstacle.closest_depth:.2f}m")
    print(f"   融合后最近角度: {result.fused_obstacle.closest_angle:.1f}°")
    print(f"   覆盖比例: {result.fused_obstacle.coverage_ratio:.2f}")
    print(f"   选择的 ego_motion 置信度: {result.ego_motion.confidence if result.ego_motion else 0:.2f}")


def test_pipeline_four_frames():
    """测试4张图处理管线"""
    print("\n" + "=" * 60)
    print("测试4张图处理管线")
    print("=" * 60)

    from ht26_vision.pipeline import VisionPipeline

    pipeline = VisionPipeline()
    status = pipeline.get_status()
    print(f"✅ VisionPipeline 创建成功")
    print(f"   状态: {status}")

    h, w = 240, 320
    front_t = np.ones((h, w, 3), dtype=np.uint8) * 128
    front_t1 = np.ones((h, w, 3), dtype=np.uint8) * 130
    back_t = np.ones((h, w, 3), dtype=np.uint8) * 120
    back_t1 = np.ones((h, w, 3), dtype=np.uint8) * 122

    result = pipeline.process_four_frames(front_t, front_t1, back_t, back_t1)
    print(f"\n处理完成:")
    print(f"   警告: {result.warnings}")
    if result.fused_obstacle:
        print(f"   最近障碍物: {result.fused_obstacle.closest_depth:.2f}m")
    if result.ego_motion:
        print(f"   平移: {result.ego_motion.translation}")

    pipeline.release()
    print(f"✅ 管线释放完成")


def main():
    print("=" * 60)
    print("HT26 视觉感知系统测试")
    print("=" * 60)

    test_types()
    test_config()
    test_trigger_capture()
    test_unet_framework()
    neural_output = test_neural_modules()
    test_vision_modules(neural_output)
    test_fusion()
    test_pipeline_four_frames()

    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
