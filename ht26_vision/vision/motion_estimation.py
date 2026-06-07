"""
运动矩阵估计

基于光流特征点对 + 深度信息，估计无人机的 ego motion（R, t）。

算法流程：
1. 从 NeuralOutput 提取背景特征点（分割标签过滤）
2. 用深度图将 2D 特征点反投影到 3D
3. 使用 cv2.findEssentialMat + cv2.recoverPose 估计运动
4. 结合时间戳计算速度
5. 指数平滑滤波

参考论文（何陶硕士论文）：
"基于视觉感知的无人机集群避障关键技术研究" 第三章
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ht26_vision.types import EgoMotion, NeuralOutput
from ht26_vision.config import POSE_CONFIG


class MotionEstimator:
    """
    运动估计器
    
    从两帧之间的光流+深度恢复无人机自身运动。
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = POSE_CONFIG
        self.config = config or {}

        self.ransac_thresh = self.config.get("ransac_threshold", cfg["ransac_threshold"])
        self.ransac_iterations = self.config.get("ransac_iterations", cfg["ransac_iterations"])
        self.min_points = self.config.get("min_points", cfg["min_points"])
        self.min_inlier_ratio = self.config.get("min_inlier_ratio", cfg["min_inlier_ratio"])
        self.depth_min = self.config.get("depth_min", cfg["depth_min"])
        self.depth_max = self.config.get("depth_max", cfg["depth_max"])
        self.smooth_velocity = self.config.get("smooth_velocity", cfg["smooth_velocity"])

        # 相机内参默认值
        self.fx = self.config.get("fx", cfg["fx"])
        self.fy = self.config.get("fy", cfg["fy"])
        self.cx = self.config.get("cx", cfg["cx"])
        self.cy = self.config.get("cy", cfg["cy"])

        # 速度平滑状态
        self.prev_translation = np.zeros(3, dtype=np.float32)
        self.prev_velocity = np.zeros(3, dtype=np.float32)
        self.prev_timestamp = None

        print(f"[MotionEstimator] 初始化: RANSAC={self.ransac_iterations}, min_points={self.min_points}")

    def estimate(
        self,
        neural_output: NeuralOutput,
        intrinsics: Optional[Dict] = None,
    ) -> EgoMotion:
        """
        估计 ego motion
        
        Args:
            neural_output: 包含特征点和深度的神经网络输出
            intrinsics: 可选的相机内参覆盖
        
        Returns:
            EgoMotion
        """
        # 提取背景特征点
        pts0, pts1 = self._extract_background_points(neural_output)
        if pts0 is None or len(pts0) < self.min_points:
            return EgoMotion.identity()

        # 采样深度
        depth_map = neural_output.depth_maps.get("depth_t")
        if depth_map is None:
            return EgoMotion.identity()

        depths, valid = self._sample_depths(depth_map, pts0)
        pts0 = pts0[valid]
        pts1 = pts1[valid]
        depths = depths[valid]

        if len(pts0) < self.min_points:
            return EgoMotion.identity()

        # 相机内参
        if intrinsics:
            fx, fy = intrinsics["fx"], intrinsics["fy"]
            cx, cy = intrinsics["cx"], intrinsics["cy"]
        else:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy

        cam_matrix = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)

        # Essential Matrix
        E, mask = cv2.findEssentialMat(
            pts0,
            pts1,
            cam_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=self.ransac_thresh,
        )
        if E is None:
            return EgoMotion.identity()

        # Recover Pose
        _, R, t, mask_pose = cv2.recoverPose(E, pts0, pts1, cam_matrix)
        inlier_mask = mask_pose.astype(bool).ravel()
        n_inliers = int(inlier_mask.sum())
        inlier_ratio = n_inliers / max(len(pts0), 1)

        if n_inliers < self.min_points or inlier_ratio < self.min_inlier_ratio:
            return EgoMotion.identity()

        # 尺度恢复：用深度的中位数
        translation = t[:, 0].astype(np.float32)
        median_depth = np.median(depths[inlier_mask])
        translation *= median_depth

        # 速度估计
        ts = neural_output.timestamp
        velocity = self._estimate_velocity(translation, ts)

        return EgoMotion(
            rotation=R.astype(np.float32),
            translation=translation,
            velocity=velocity,
            confidence=float(inlier_ratio),
            inlier_ratio=float(inlier_ratio),
            n_inliers=n_inliers,
        )

    def _extract_background_points(
        self,
        neural_output: NeuralOutput,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        提取背景特征点
        
        使用分割标签过滤：背景标签的特征点用于运动估计
        （背景点光流反映相机自身运动）
        """
        points_t = neural_output.feature_points.get("points_t")
        points_t1 = neural_output.feature_points.get("points_t_plus_1")
        labels = neural_output.segmentation.get("labels")

        if points_t is None or points_t1 is None or len(points_t) == 0:
            return None

        # 如果没有分割标签，全部视为背景
        if labels is None or len(labels) != len(points_t):
            return points_t, points_t1

        # 识别背景标签（光流最小的簇）
        from ht26_vision.neural.segmentation import TraditionalSegmenter
        segmenter = TraditionalSegmenter()
        segment_info = neural_output.segmentation.get("segments", {})
        bg_label = segmenter.identify_background(labels, segment_info)

        mask = labels == bg_label
        if mask.sum() < self.min_points:
            # 背景点太少，用全部点
            return points_t, points_t1

        return points_t[mask], points_t1[mask]

    def _sample_depths(
        self,
        depth_map: np.ndarray,
        coords: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """从深度图采样坐标对应的深度"""
        h, w = depth_map.shape
        xs = np.clip(coords[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(coords[:, 1], 0, h - 1).astype(np.int32)
        depths = depth_map[ys, xs]
        valid = (depths > self.depth_min) & (depths < self.depth_max)
        return depths, valid

    def _estimate_velocity(
        self,
        translation: np.ndarray,
        timestamp: float,
    ) -> np.ndarray:
        """速度估计（指数平滑）"""
        if self.prev_timestamp is None or timestamp <= self.prev_timestamp:
            self.prev_translation = translation.copy()
            self.prev_timestamp = timestamp
            return np.zeros(3, dtype=np.float32)

        dt = max(timestamp - self.prev_timestamp, 1e-3)
        raw_velocity = (translation - self.prev_translation) / dt

        smoothed = (
            self.smooth_velocity * self.prev_velocity
            + (1.0 - self.smooth_velocity) * raw_velocity
        )

        self.prev_velocity = smoothed.copy()
        self.prev_translation = translation.copy()
        self.prev_timestamp = timestamp

        return smoothed.astype(np.float32)

    def reset(self) -> None:
        """重置状态"""
        self.prev_translation = np.zeros(3, dtype=np.float32)
        self.prev_velocity = np.zeros(3, dtype=np.float32)
        self.prev_timestamp = None
