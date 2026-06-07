"""
神经网络感知主模块

整合 Monodepth2（深度）+ RAFT（光流）+ 聚类分割，
输出标准化的 NeuralOutput，供视觉处理模块使用。

设计原则：
- 帧对处理（current, previous）
- CPU 优化（减少不必要的 tensor 拷贝）
- 置信度评估（质量不好的帧标记警告）
"""

import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ht26_vision.types import NeuralOutput
from ht26_vision.config import (
    DEPTH_CONFIG,
    FLOW_CONFIG,
    FEATURE_CONFIG,
    SEGMENTATION_CONFIG,
    UNET_CONFIG,
)

from .depth_estimator import Monodepth2Estimator
from .flow_processor import FlowProcessor
from .segmentation import TraditionalSegmenter
from .unet_segmenter import UNetSegmenter


class NeuralPerception:
    """
    神经网络感知主模块
    
    输入：两帧图像（t, t+1）
    输出：NeuralOutput（深度、光流、特征点、分割、质量指标）
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = self._default_config()
        if config:
            self.config.update(config)

        self.frame_idx = 0
        self.current_timestamp = 0.0

        # 子模块
        self.depth_estimator: Optional[Monodepth2Estimator] = None
        self.flow_processor: Optional[FlowProcessor] = None
        self.segmenter: Optional[TraditionalSegmenter] = None

        self._init_modules()

        print(f"[NeuralPerception] 初始化完成 (设备: {self.config['device']})")

    def _default_config(self) -> Dict:
        return {
            "device": "cpu",
            "depth_model_path": DEPTH_CONFIG["model_path"],
            "flow_model_path": FLOW_CONFIG["model_path"],
            "flow_iterations": FLOW_CONFIG["iterations"],
            "feature_grid_step": FEATURE_CONFIG["grid_step"],
            "flow_magnitude_threshold": FEATURE_CONFIG["flow_magnitude_threshold"],
            "max_flow_magnitude": FEATURE_CONFIG["max_flow_magnitude"],
            "segmentation_method": SEGMENTATION_CONFIG["method"],
            "n_clusters": SEGMENTATION_CONFIG["n_clusters"],
            "min_features": FEATURE_CONFIG["min_features"],
            "flow_confidence_threshold": 0.3,
            "min_valid_depth_ratio": 0.2,
        }

    def _init_modules(self) -> None:
        """初始化子模块（按需加载，失败不阻塞）"""
        # 深度估计
        try:
            self.depth_estimator = Monodepth2Estimator(
                model_path=self.config["depth_model_path"],
                device=self.config["device"],
            )
        except Exception as e:
            print(f"[NeuralPerception] ⚠️ 深度估计器加载失败: {e}")

        # 光流
        try:
            self.flow_processor = FlowProcessor(
                model_path=self.config["flow_model_path"],
                iterations=self.config["flow_iterations"],
                use_gpu=(self.config["device"] == "cuda"),
            )
        except Exception as e:
            print(f"[NeuralPerception] ⚠️ 光流处理器加载失败: {e}")

        # 分割：优先使用 U-Net（如果权重存在），否则 fallback 到聚类
        if UNET_CONFIG.get("enabled", False):
            try:
                self.segmenter = UNetSegmenter(
                    model_path=UNET_CONFIG.get("model_path"),
                    device=self.config["device"],
                    fallback_to_clustering=UNET_CONFIG.get("fallback_to_clustering", True),
                )
                print("[NeuralPerception] 使用 U-Net 分割器")
            except Exception as e:
                print(f"[NeuralPerception] U-Net 加载失败，使用聚类 fallback: {e}")
                self.segmenter = TraditionalSegmenter(
                    method=self.config["segmentation_method"],
                    n_clusters=self.config["n_clusters"],
                )
        else:
            self.segmenter = TraditionalSegmenter(
                method=self.config["segmentation_method"],
                n_clusters=self.config["n_clusters"],
            )
            print("[NeuralPerception] 使用聚类分割器")

    def process_pair(
        self,
        frame_t: np.ndarray,
        frame_t1: np.ndarray,
        image_for_segmentation: np.ndarray = None,
    ) -> NeuralOutput:
        """
        处理图像对
        
        Args:
            frame_t: t 时刻图像 [H, W, 3] BGR
            frame_t1: t+1 时刻图像 [H, W, 3] BGR
        
        Returns:
            NeuralOutput
        """
        start_time = time.time()
        self.current_timestamp = time.time()
        self.frame_idx += 1

        h, w = frame_t.shape[:2]

        # 转换为 RGB（神经网络需要）
        frame_t_rgb = cv2.cvtColor(frame_t, cv2.COLOR_BGR2RGB)
        frame_t1_rgb = cv2.cvtColor(frame_t1, cv2.COLOR_BGR2RGB)

        try:
            # ===== 1. 光流估计 =====
            flow_start = time.time()
            if self.flow_processor is not None:
                flow_field = self.flow_processor.compute_flow(frame_t_rgb, frame_t1_rgb)
                flow_time = time.time() - flow_start

                # 提取特征点
                points_t, points_t1, flow_vectors, valid_mask = self.flow_processor.extract_features(
                    flow_field,
                    grid_step=self.config["feature_grid_step"],
                    threshold=self.config["flow_magnitude_threshold"],
                    max_magnitude=self.config["max_flow_magnitude"],
                )
                n_features = len(points_t)

                # 光流置信度：合理范围内的像素比例
                flow_mag = np.sqrt(flow_field[:, :, 0] ** 2 + flow_field[:, :, 1] ** 2)
                flow_confidence = float(np.mean(
                    (flow_mag > 0.1) & (flow_mag < self.config["max_flow_magnitude"])
                ))
            else:
                flow_field = np.zeros((h, w, 2), dtype=np.float32)
                points_t = np.empty((0, 2), dtype=np.float32)
                points_t1 = np.empty((0, 2), dtype=np.float32)
                flow_vectors = np.empty((0, 2), dtype=np.float32)
                valid_mask = np.zeros(0, dtype=bool)
                n_features = 0
                flow_time = 0.0
                flow_confidence = 0.0

            # ===== 2. 深度估计 =====
            depth_start = time.time()
            if self.depth_estimator is not None:
                depth_t = self.depth_estimator.estimate(frame_t, input_format="BGR")
                depth_t1 = self.depth_estimator.estimate(frame_t1, input_format="BGR")
                depth_time = time.time() - depth_start

                valid_depth_t = depth_t > 0.1
                valid_depth_t1 = depth_t1 > 0.1
                valid_depth_ratio = float(np.mean(valid_depth_t & valid_depth_t1))
                depth_confidence = min(valid_depth_ratio * 2, 1.0)
            else:
                depth_t = np.ones((h, w), dtype=np.float32) * 10.0
                depth_t1 = depth_t.copy()
                valid_depth_t = np.ones((h, w), dtype=bool)
                valid_depth_t1 = valid_depth_t.copy()
                valid_depth_ratio = 1.0
                depth_time = 0.0
                depth_confidence = 0.0

            # ===== 3. 分割 =====
            seg_start = time.time()
            if n_features > 10 and self.segmenter is not None:
                # 采样特征点对应的深度
                depths_sampled = self._sample_depths(depth_t, points_t)
                # U-Net 需要原始图像，聚类不需要
                seg_kwargs = {}
                if image_for_segmentation is not None and hasattr(self.segmenter, 'predict_image'):
                    seg_kwargs["image"] = cv2.cvtColor(image_for_segmentation, cv2.COLOR_BGR2RGB)
                labels, segment_info = self.segmenter.segment(
                    points_t, flow_vectors, depths_sampled, **seg_kwargs
                )
                n_segments = len(segment_info)
                seg_method = getattr(self.segmenter, '__class__').__name__
            else:
                labels = np.zeros(n_features, dtype=int)
                segment_info = {}
                n_segments = 0
                seg_method = "fallback"
            seg_time = time.time() - seg_start

            # ===== 4. 质量评估 =====
            quality_metrics = self._assess_quality(
                flow_confidence,
                depth_confidence,
                n_features,
                n_segments,
                valid_depth_ratio,
            )

            # ===== 5. 组装输出 =====
            neural_output = NeuralOutput(
                timestamp=self.current_timestamp,
                frame_idx=self.frame_idx,
                input_resolution=(w, h),
            )

            neural_output.optical_flow = {
                "flow_field": flow_field,
                "flow_confidence": flow_confidence,
                "valid_mask": valid_mask,
                "processing_time": flow_time,
            }

            neural_output.depth_maps = {
                "depth_t": depth_t,
                "depth_t_plus_1": depth_t1,
                "depth_range": [0.1, 30.0],
                "depth_confidence": depth_confidence,
                "valid_depth_mask_t": valid_depth_t,
                "valid_depth_mask_t_plus_1": valid_depth_t1,
                "processing_time": depth_time,
            }

            neural_output.feature_points = {
                "points_t": points_t,
                "points_t_plus_1": points_t1,
                "flow_vectors": flow_vectors,
                "n_features": n_features,
                "n_valid": int(np.sum(valid_mask)),
                "extraction_method": "grid_flow",
            }

            neural_output.segmentation = {
                "labels": labels,
                "segments": segment_info,
                "n_segments": n_segments,
                "method": seg_method,
                "processing_time": seg_time,
            }

            neural_output.quality_metrics = quality_metrics

            total_time = time.time() - start_time
            neural_output.debug = {
                "total_processing_time": total_time,
                "flow_time": flow_time,
                "depth_time": depth_time,
                "seg_time": seg_time,
            }

            # 警告
            warnings = []
            if flow_confidence < self.config["flow_confidence_threshold"]:
                warnings.append("low_flow_confidence")
            if valid_depth_ratio < self.config["min_valid_depth_ratio"]:
                warnings.append("insufficient_depth_coverage")
            if n_features < self.config["min_features"]:
                warnings.append("insufficient_features")
            neural_output.quality_metrics["warnings"] = warnings

            return neural_output

        except Exception as e:
            print(f"[NeuralPerception] 处理失败: {e}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_output(h, w)

    def _sample_depths(
        self,
        depth_map: np.ndarray,
        coords: np.ndarray,
    ) -> np.ndarray:
        """从深度图采样特征点对应的深度"""
        h, w = depth_map.shape
        xs = np.clip(coords[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(coords[:, 1], 0, h - 1).astype(np.int32)
        return depth_map[ys, xs]

    def _assess_quality(
        self,
        flow_conf: float,
        depth_conf: float,
        n_features: int,
        n_segments: int,
        valid_depth_ratio: float,
    ) -> Dict:
        """评估感知质量"""
        feature_conf = min(n_features / 100.0, 1.0)
        seg_conf = min(n_segments / 2.0, 1.0) if n_segments > 0 else 0.5

        overall = (
            flow_conf * 0.3 +
            depth_conf * 0.3 +
            feature_conf * 0.2 +
            seg_conf * 0.1 +
            valid_depth_ratio * 0.1
        )

        return {
            "overall_confidence": float(overall),
            "flow_confidence": float(flow_conf),
            "depth_confidence": float(depth_conf),
            "feature_confidence": float(feature_conf),
            "segmentation_confidence": float(seg_conf),
            "warnings": [],
        }

    def _create_fallback_output(self, h: int, w: int) -> NeuralOutput:
        """创建降级输出"""
        return NeuralOutput(
            timestamp=self.current_timestamp,
            frame_idx=self.frame_idx,
            input_resolution=(w, h),
            optical_flow={
                "flow_field": np.zeros((h, w, 2), dtype=np.float32),
                "flow_confidence": 0.0,
                "error": "processing_failed",
            },
            depth_maps={
                "depth_t": np.ones((h, w), dtype=np.float32) * 10.0,
                "depth_t_plus_1": np.ones((h, w), dtype=np.float32) * 10.0,
                "depth_confidence": 0.0,
                "error": "processing_failed",
            },
            feature_points={
                "points_t": np.empty((0, 2), dtype=np.float32),
                "n_features": 0,
                "error": "insufficient_data",
            },
            segmentation={
                "labels": np.array([], dtype=int),
                "n_segments": 0,
                "method": "fallback",
            },
            quality_metrics={
                "overall_confidence": 0.0,
                "warnings": ["processing_failed", "fallback_mode"],
            },
            debug={"total_processing_time": 0.0, "error": "processing_failed"},
        )

    def get_status(self) -> Dict:
        return {
            "initialized": True,
            "frame_count": self.frame_idx,
            "device": self.config["device"],
            "submodules": {
                "depth_estimator": self.depth_estimator is not None,
                "flow_processor": self.flow_processor is not None,
                "segmenter": self.segmenter is not None,
            },
        }
