"""
核心数据类型定义

标准化整个视觉处理管线的数据接口，便于模块间解耦
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray


@dataclass
class EgoMotion:
    """无人机自身运动估计（从光流+深度恢复）"""
    rotation: Array = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    translation: Array = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    velocity: Array = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    transform: Array = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    confidence: float = 0.0
    inlier_ratio: float = 0.0
    n_inliers: int = 0
    covariance: Optional[Array] = None
    warnings: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.transform is None or self.transform.shape != (4, 4):
            self.transform = np.eye(4, dtype=np.float32)
        self.transform[:3, :3] = self.rotation
        self.transform[:3, 3] = self.translation

    def __repr__(self) -> str:
        return (f"EgoMotion(t={self.translation.round(3)}, "
                f"conf={self.confidence:.3f}, n_inliers={self.n_inliers})")

    @classmethod
    def identity(cls) -> "EgoMotion":
        return cls()

    def as_dict(self) -> Dict[str, Array]:
        return {
            "rotation": self.rotation,
            "translation": self.translation,
            "velocity": self.velocity,
            "transform": self.transform,
            "confidence": self.confidence,
            "inlier_ratio": self.inlier_ratio,
            "n_inliers": self.n_inliers,
        }


@dataclass
class ObstaclePolarFrame:
    """
    极化障碍物信息帧
    
    将深度图按角度分块后得到的一维障碍物距离表示，
    直接输出给集群控制模块使用。
    """
    angles: Array                           # 角度向量 [num_bins]，弧度 [-π, π]
    depths: Array                           # 距离向量 [num_bins]，单位：米
    safety_mask: Array                      # 安全区域掩码 [num_bins]，True=安全
    forbidden_mask: Array                   # 禁飞区域掩码 [num_bins]，True=禁止
    closest_angle: float                    # 最近障碍物角度（度）
    closest_depth: float                    # 最近障碍物距离（米）
    coverage_ratio: float                   # 有效覆盖比例
    n_clusters: int = 0                     # 检测到的障碍物聚类数
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def empty(cls, num_bins: int, max_depth: float = np.inf) -> "ObstaclePolarFrame":
        angles = np.linspace(-np.pi, np.pi, num_bins, endpoint=False).astype(np.float32)
        depths = np.full(num_bins, max_depth, dtype=np.float32)
        mask = np.zeros(num_bins, dtype=bool)
        return cls(
            angles=angles,
            depths=depths,
            safety_mask=mask.copy(),
            forbidden_mask=mask.copy(),
            closest_angle=0.0,
            closest_depth=float(max_depth),
            coverage_ratio=0.0,
            warnings=["empty"],
        )

    def as_dict(self) -> Dict:
        return {
            "angles": self.angles,
            "depths": self.depths,
            "safety_mask": self.safety_mask,
            "forbidden_mask": self.forbidden_mask,
            "closest_angle": self.closest_angle,
            "closest_depth": self.closest_depth,
            "coverage_ratio": self.coverage_ratio,
            "n_clusters": self.n_clusters,
        }


@dataclass
class PolarHistorySnapshot:
    """极化障碍物历史帧快照"""
    timestamp: float
    frame_idx: int
    angles: Array
    depths: Array
    weights: Array


@dataclass
class PolarHistoryBuffer:
    """
    极化障碍物时序融合缓冲区
    
    多帧加权融合，防止单帧噪声导致的障碍物信息闪烁。
    """
    num_bins: int
    max_length: int = 6
    decay: float = 0.7
    _buffer: deque = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._buffer = deque(maxlen=self.max_length)

    def push(
        self,
        timestamp: float,
        frame_idx: int,
        angles: Array,
        depths: Array,
        quality: float = 1.0,
    ) -> None:
        if len(angles) != self.num_bins or len(depths) != self.num_bins:
            raise ValueError("角度/深度向量长度必须与 num_bins 匹配")
        weights = np.full(self.num_bins, quality, dtype=np.float32)
        self._buffer.append(
            PolarHistorySnapshot(
                timestamp=timestamp,
                frame_idx=frame_idx,
                angles=angles.astype(np.float32),
                depths=depths.astype(np.float32),
                weights=weights,
            )
        )

    def fused_depths(self) -> Optional[Array]:
        """指数加权平均融合多帧深度"""
        if not self._buffer:
            return None
        accum = np.zeros(self.num_bins, dtype=np.float32)
        weight_sum = np.zeros(self.num_bins, dtype=np.float32)
        weight = 1.0
        for snapshot in reversed(self._buffer):
            accum += snapshot.depths * weight
            weight_sum += snapshot.weights * weight
            weight *= self.decay
        weight_sum[weight_sum == 0.0] = 1.0
        return accum / weight_sum

    def latest(self) -> Optional[PolarHistorySnapshot]:
        return self._buffer[-1] if self._buffer else None

    def __len__(self) -> int:
        return len(self._buffer)


@dataclass
class PointCloud:
    """
    3D 点云
    
    从深度图反投影得到的三维空间点，可用于障碍物建模和可视化。
    """
    points: Array           # [N, 3] 三维坐标 (X, Y, Z)，单位：米
    colors: Optional[Array] = None  # [N, 3] RGB 颜色（可选）
    labels: Optional[Array] = None  # [N] 语义标签（0=背景, 1=障碍物, 2=同伴）
    confidence: Optional[Array] = None  # [N] 每个点的置信度

    @property
    def n_points(self) -> int:
        return len(self.points)

    def filter_by_depth(self, min_d: float, max_d: float) -> "PointCloud":
        """按深度范围过滤点云"""
        depths = np.linalg.norm(self.points, axis=1)
        mask = (depths >= min_d) & (depths <= max_d)
        return self._apply_mask(mask)

    def filter_by_label(self, labels: List[int]) -> "PointCloud":
        """按标签过滤点云"""
        if self.labels is None:
            return self
        mask = np.isin(self.labels, labels)
        return self._apply_mask(mask)

    def voxel_downsample(self, voxel_size: float) -> "PointCloud":
        """体素下采样，减少点云数量"""
        if self.n_points == 0:
            return self
        # 简单体素栅格化
        coords = np.floor(self.points / voxel_size).astype(np.int32)
        unique_coords, unique_indices = np.unique(coords, axis=0, return_index=True)
        return self._apply_mask(np.isin(np.arange(self.n_points), unique_indices))

    def _apply_mask(self, mask: Array) -> "PointCloud":
        new_points = self.points[mask]
        new_colors = self.colors[mask] if self.colors is not None else None
        new_labels = self.labels[mask] if self.labels is not None else None
        new_conf = self.confidence[mask] if self.confidence is not None else None
        return PointCloud(
            points=new_points,
            colors=new_colors,
            labels=new_labels,
            confidence=new_conf,
        )


@dataclass
class NeuralOutput:
    """
    神经网络感知输出
    
    标准化接口，包含深度、光流、特征点、分割等所有神经网络输出信息。
    """
    timestamp: float = 0.0
    frame_idx: int = 0
    input_resolution: Tuple[int, int] = (320, 240)
    
    # 光流信息
    optical_flow: Dict = field(default_factory=dict)
    
    # 深度信息
    depth_maps: Dict = field(default_factory=dict)
    
    # 特征点信息
    feature_points: Dict = field(default_factory=dict)
    
    # 分割信息
    segmentation: Dict = field(default_factory=dict)
    
    # 质量指标
    quality_metrics: Dict = field(default_factory=dict)
    
    # 调试信息
    debug: Dict = field(default_factory=dict)

    def is_valid(self) -> bool:
        """检查输出是否有效（置信度足够）"""
        conf = self.quality_metrics.get("overall_confidence", 0.0)
        return conf > 0.1


@dataclass
class VisualState:
    """
    单帧完整的视觉状态
    
    聚合神经网络输出、障碍物信息、运动估计、点云等所有视觉处理结果，
    作为一帧的完整输出传递给集群控制。
    """
    timestamp: float = 0.0
    frame_idx: int = -1
    camera_name: str = ""           # "front" 或 "back"
    
    ego_motion: EgoMotion = field(default_factory=EgoMotion)
    obstacle_frame: Optional[ObstaclePolarFrame] = None
    point_cloud: Optional[PointCloud] = None
    
    # 历史融合
    history_angles: Optional[Array] = None
    history_depths: Optional[Array] = None
    history_valid_ratio: float = 0.0
    
    # 质量与调试
    quality: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    debug: Dict[str, float] = field(default_factory=dict)

    def to_payload(self) -> Dict:
        """转换为可序列化的控制模块输入"""
        payload = {
            "timestamp": self.timestamp,
            "frame_idx": self.frame_idx,
            "camera": self.camera_name,
            "ego_motion": self.ego_motion.as_dict(),
            "quality": self.quality,
            "warnings": self.warnings,
        }
        if self.obstacle_frame is not None:
            payload["obstacle_polar"] = self.obstacle_frame.as_dict()
        if self.point_cloud is not None:
            payload["point_cloud"] = {
                "n_points": self.point_cloud.n_points,
            }
        if self.history_angles is not None and self.history_depths is not None:
            payload["history"] = {
                "angles": self.history_angles.tolist(),
                "depths": self.history_depths.tolist(),
                "valid_ratio": self.history_valid_ratio,
            }
        if self.debug:
            payload["debug"] = self.debug
        return payload


@dataclass
class DualCameraState:
    """
    双摄像头融合状态
    
    融合前视+后视摄像头的视觉状态，生成 360° 障碍物信息。
    """
    timestamp: float = 0.0
    frame_idx: int = -1
    
    front_state: Optional[VisualState] = None
    back_state: Optional[VisualState] = None
    
    # 融合后的 360° 障碍物信息
    fused_obstacle: Optional[ObstaclePolarFrame] = None
    
    # 融合后的全局点云
    fused_point_cloud: Optional[PointCloud] = None
    
    # 融合后的运动估计（取置信度高的）
    ego_motion: Optional[EgoMotion] = None
    
    quality: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_payload(self) -> Dict:
        payload = {
            "timestamp": self.timestamp,
            "frame_idx": self.frame_idx,
            "quality": self.quality,
            "warnings": self.warnings,
        }
        if self.fused_obstacle is not None:
            payload["obstacle_polar_360"] = self.fused_obstacle.as_dict()
        if self.ego_motion is not None:
            payload["ego_motion"] = self.ego_motion.as_dict()
        if self.fused_point_cloud is not None:
            payload["point_cloud"] = {
                "n_points": self.fused_point_cloud.n_points,
            }
        return payload
