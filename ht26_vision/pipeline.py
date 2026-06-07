"""
HT26 视觉处理主管线（触发式帧捕获版）

适配实体无人机触发式拍照模式：
- 不持续接收 MJPEG 视频流
- 按需触发捕获：一次获取 4 张图（前视 t/t+1 + 后视 t/t+1）
- 处理一次后释放资源，不用每帧都跑神经网络

处理流程：
    触发捕获 → 4张图（front_t, front_t1, back_t, back_t1）
        ↓
    前视 NeuralPerception（深度 + 光流 + 分割）
    后视 NeuralPerception（深度 + 光流 + 分割）
        ↓
    ├─ ObstacleProcessor → 极化障碍物
    ├─ PointCloudBuilder → 3D 点云
    ├─ MotionEstimator → 运动矩阵
    └─ VisualState（单摄像头状态）
        ↓
    DualCameraFusion（前视 + 后视 → 360°）
        ↓
    DualCameraState → 集群控制输入

使用方式：
    # 方式1：直接传入4张图
    with VisionPipeline() as pipeline:
        result = pipeline.process_four_frames(
            front_t, front_t1,
            back_t, back_t1,
        )

    # 方式2：自动触发捕获
    with VisionPipeline(trigger_capture=True) as pipeline:
        result = pipeline.trigger_and_process(interval_ms=100)
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np

from ht26_vision.types import (
    DualCameraState,
    EgoMotion,
    NeuralOutput,
    ObstaclePolarFrame,
    PointCloud,
    VisualState,
)
from ht26_vision.neural import NeuralPerception
from ht26_vision.vision import (
    DualCameraFusion,
    MotionEstimator,
    ObstacleProcessor,
    PointCloudBuilder,
)


def _timing(name: str, t0: float, timings: dict):
    """记录单个步骤耗时（毫秒）"""
    dt = (time.time() - t0) * 1000.0
    timings[name] = dt
    return dt


class VisionPipeline:
    """
    视觉处理主管线（触发式版）
    """

    def __init__(self, config: Optional[Dict] = None, trigger_capture: bool = False):
        self.config = config or {}
        self._initialized = False
        self._frame_idx = 0

        # 子模块
        self.neural_perception: Optional[NeuralPerception] = None
        self.obstacle_processor: Optional[ObstacleProcessor] = None
        self.point_cloud_builder: Optional[PointCloudBuilder] = None
        self.motion_estimator: Optional[MotionEstimator] = None
        self.camera_fusion: Optional[DualCameraFusion] = None

        # 触发式捕获（可选）
        self.trigger_capture = trigger_capture
        self.capture = None
        if trigger_capture:
            from ht26_vision.receiver import DualCameraTriggerCapture
            self.capture = DualCameraTriggerCapture()

        print("[VisionPipeline] 管线创建完成")

    def initialize(self) -> bool:
        """初始化所有子模块"""
        if self._initialized:
            return True

        try:
            print("[VisionPipeline] 初始化子模块...")

            self.neural_perception = NeuralPerception(
                config=self.config.get("neural")
            )
            self.obstacle_processor = ObstacleProcessor(
                **self.config.get("obstacle", {})
            )
            self.point_cloud_builder = PointCloudBuilder(
                **self.config.get("point_cloud", {})
            )
            self.motion_estimator = MotionEstimator(
                config=self.config.get("pose")
            )
            self.camera_fusion = DualCameraFusion(
                **self.config.get("fusion", {})
            )

            self._initialized = True
            print("[VisionPipeline] ✅ 初始化完成")
            return True

        except Exception as e:
            print(f"[VisionPipeline] ❌ 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def process_four_frames(
        self,
        front_t: np.ndarray,
        front_t1: np.ndarray,
        back_t: np.ndarray,
        back_t1: np.ndarray,
    ) -> DualCameraState:
        """
        处理 4 张图（前视/后视各2帧）
        
        Args:
            front_t: 前视 t 时刻帧
            front_t1: 前视 t+1 时刻帧
            back_t: 后视 t 时刻帧
            back_t1: 后视 t+1 时刻帧
        
        Returns:
            DualCameraState
        """
        return self.process_camera_dict({
            "front": (front_t, front_t1),
            "back": (back_t, back_t1),
        })

    def process_camera_dict(
        self,
        frames_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> DualCameraState:
        """
        从字典处理任意视角的帧对（支持单目/多视角灵活输入）
        
        Args:
            frames_dict: {视角名: (frame_t, frame_t1)}
        
        Returns:
            DualCameraState
        """
        if not self._initialized:
            if not self.initialize():
                return DualCameraState(warnings=["pipeline_init_failed"])

        self._frame_idx += 1
        timestamp = time.time()

        # 处理所有有数据的视角
        states = {}
        for camera_name, (frame_t, frame_t1) in frames_dict.items():
            state = self._process_camera_pair(
                camera_name, frame_t, frame_t1, timestamp
            )
            states[camera_name] = state

        # 提取 front / back 用于融合（兼容现有 DualCameraFusion）
        front_state = states.get("front")
        back_state = states.get("back")

        t_fusion = time.time()
        if self.camera_fusion is not None:
            result = self.camera_fusion.fuse(front_state, back_state)
            result.frame_idx = self._frame_idx
        else:
            result = DualCameraState(
                timestamp=timestamp,
                frame_idx=self._frame_idx,
                front_state=front_state,
                back_state=back_state,
                warnings=["fusion_not_initialized"],
            )
        result.quality["fusion_time_ms"] = (time.time() - t_fusion) * 1000.0

        # 保留其他视角状态（left/right 等）供上层使用
        for name, state in states.items():
            if name not in ("front", "back"):
                setattr(result, f"{name}_state", state)

        return result

    def trigger_and_process(
        self,
        interval_ms: float = 100.0,
    ) -> DualCameraState:
        """
        触发捕获并处理（自动获取4张图）
        
        Args:
            interval_ms: 两帧之间的时间间隔（毫秒）
        
        Returns:
            DualCameraState
        """
        if self.capture is None:
            return DualCameraState(warnings=["trigger_capture_not_enabled"])

        # 捕获4张图
        print(f"[VisionPipeline] 触发捕获（间隔 {interval_ms}ms）...")
        pairs = self.capture.capture_all_pairs(interval_ms=interval_ms)

        front_t, front_t1 = pairs.get("front", (None, None))
        back_t, back_t1 = pairs.get("back", (None, None))

        if front_t is None or front_t1 is None:
            return DualCameraState(warnings=["front_capture_failed"])
        if back_t is None or back_t1 is None:
            return DualCameraState(warnings=["back_capture_failed"])

        return self.process_four_frames(front_t, front_t1, back_t, back_t1)

    def _process_camera_pair(
        self,
        camera_name: str,
        frame_t: np.ndarray,
        frame_t1: np.ndarray,
        timestamp: float,
    ) -> Optional[VisualState]:
        """处理单个摄像头的帧对"""
        try:
            timings: Dict[str, float] = {}
            t0 = time.time()

            # 1. 神经网络感知
            # U-Net 需要原始图像，传入 frame_t 作为分割输入
            neural_output = self.neural_perception.process_pair(
                frame_t, frame_t1,
                image_for_segmentation=frame_t,
            )
            _timing("neural_perception", t0, timings)

            # 2. 极化障碍物
            t1 = time.time()
            obstacle = None
            if self.obstacle_processor is not None and neural_output.is_valid():
                obstacle = self.obstacle_processor.process(neural_output)
            _timing("obstacle", t1, timings)

            # 3. 点云
            t2 = time.time()
            point_cloud = None
            if self.point_cloud_builder is not None:
                point_cloud = self.point_cloud_builder.build(neural_output)
            _timing("point_cloud", t2, timings)

            # 4. 运动估计
            t3 = time.time()
            ego_motion = None
            if self.motion_estimator is not None:
                ego_motion = self.motion_estimator.estimate(neural_output)
            _timing("motion_estimation", t3, timings)

            # 合并 neural 内部计时（毫秒）
            neural_debug = dict(neural_output.debug)
            for k, v in neural_debug.items():
                if k.endswith("_time") or k == "total_processing_time":
                    timings[f"neural_{k}"] = v * 1000.0

            return VisualState(
                timestamp=timestamp,
                frame_idx=self._frame_idx,
                camera_name=camera_name,
                ego_motion=ego_motion or EgoMotion.identity(),
                obstacle_frame=obstacle,
                point_cloud=point_cloud,
                quality=neural_output.quality_metrics,
                warnings=neural_output.quality_metrics.get("warnings", []),
                debug=timings,
            )

        except Exception as e:
            print(f"[VisionPipeline] {camera_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()
            return VisualState(
                timestamp=timestamp,
                frame_idx=self._frame_idx,
                camera_name=camera_name,
                warnings=[f"{camera_name}_processing_failed: {str(e)}"],
            )

    def reset(self) -> None:
        """重置状态"""
        self._frame_idx = 0
        if self.obstacle_processor is not None:
            self.obstacle_processor.reset()
        if self.motion_estimator is not None:
            self.motion_estimator.reset()

    def release(self) -> None:
        """释放资源"""
        self.reset()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        self._initialized = False

    def get_status(self) -> Dict:
        """获取管线状态"""
        return {
            "initialized": self._initialized,
            "frame_idx": self._frame_idx,
            "trigger_capture": self.trigger_capture,
            "modules": {
                "neural_perception": self.neural_perception is not None,
                "obstacle_processor": self.obstacle_processor is not None,
                "point_cloud_builder": self.point_cloud_builder is not None,
                "motion_estimator": self.motion_estimator is not None,
                "camera_fusion": self.camera_fusion is not None,
            },
        }

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
