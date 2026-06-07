"""
极化障碍物信息提取

算法（来自中期报告）：
1. 将深度图按角度竖向分块（默认 72 份 = 每 5° 一份）
2. 对每一份，在图像高度 45%~55% 范围内取最小深度
   （排除地面干扰：地面在 0%~45%，有效障碍物在 45%~55%）
3. 用一维浮点向量存储角度，另一维存储对应深度
4. 时序融合：多帧加权平均，防止闪烁

关键改进（实体环境适配）：
- QVGA (320x240) 下角度分辨率降低， bins 可适当减少
- 深度值需要与 Monodepth2 的 scale_factor 配合校准
- 置信度低的帧不加入时序融合
"""

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from ht26_vision.types import NeuralOutput, ObstaclePolarFrame, PolarHistoryBuffer
from ht26_vision.config import OBSTACLE_CONFIG


class ObstacleProcessor:
    """
    障碍物极坐标映射与历史融合模块
    
    将神经网络生成的深度图转化为控制层可用的扇区障碍物信息。
    """

    def __init__(
        self,
        num_bins: int = None,
        max_distance: float = None,
        fov_horizontal: float = 90.0,
        history_size: int = None,
        decay_factor: float = None,
        ground_exclude_top: float = None,
        ground_exclude_bottom: float = None,
        safety_distance: float = None,
    ):
        cfg = OBSTACLE_CONFIG
        self.num_bins = num_bins or cfg["num_bins"]
        self.max_distance = max_distance or cfg["max_distance"]
        self.fov_horizontal = fov_horizontal
        self.history_size = history_size or cfg["history_size"]
        self.decay_factor = decay_factor or cfg["decay_factor"]
        self.ground_exclude_top = ground_exclude_top or cfg["ground_exclude_top"]
        self.ground_exclude_bottom = ground_exclude_bottom or cfg["ground_exclude_bottom"]
        self.safety_distance = safety_distance or cfg["safety_distance"]

        # 时序融合缓冲区
        self.polar_buffer = deque(maxlen=self.history_size)

        # 预计算角度数组
        self.angles = np.linspace(-np.pi, np.pi, self.num_bins, endpoint=False).astype(np.float32)

        print(
            f"[ObstacleProcessor] 初始化: "
            f"bins={self.num_bins}, FOV={fov_horizontal}°, "
            f"history={self.history_size}, ground_exclude={self.ground_exclude_top:.0%}-{self.ground_exclude_bottom:.0%}"
        )

    def process(
        self,
        neural_output: NeuralOutput,
        intrinsics: Optional[Dict] = None,
    ) -> ObstaclePolarFrame:
        """
        处理单帧神经网络输出，得到极化障碍物信息
        
        Args:
            neural_output: 神经网络输出
            intrinsics: 相机内参 {'fx', 'fy', 'cx', 'cy'}
        
        Returns:
            ObstaclePolarFrame
        """
        # 1. 从深度图提取极坐标信息
        current_polar = self._extract_from_depth(neural_output, intrinsics)

        # 2. 推入缓冲区
        self.polar_buffer.append(current_polar)

        # 3. 历史融合
        fused_distances = self._fuse_temporal()

        # 4. 获取最近障碍物
        closest_depth, closest_angle = self._get_closest(fused_distances)

        # 5. 安全区域
        safety_mask = fused_distances > self.safety_distance

        return ObstaclePolarFrame(
            angles=self.angles,
            depths=fused_distances.astype(np.float32),
            safety_mask=safety_mask,
            forbidden_mask=np.zeros(self.num_bins, dtype=bool),
            closest_angle=closest_angle,
            closest_depth=closest_depth,
            coverage_ratio=float(np.mean(fused_distances < self.max_distance)),
            warnings=[],
        )

    def _extract_from_depth(
        self,
        neural_output: NeuralOutput,
        intrinsics: Optional[Dict],
    ) -> np.ndarray:
        """
        从深度图提取障碍物距离
        
        核心算法：
        - 对深度图每一列，在 ground_exclude 范围内取最小深度
        - 将像素列坐标映射到角度
        - 按角度 bins 聚合
        """
        distances = np.full(self.num_bins, self.max_distance, dtype=np.float32)

        depth_map = neural_output.depth_maps.get("depth_t")
        if depth_map is None:
            return distances

        # 质量检查
        confidence = neural_output.quality_metrics.get("overall_confidence", 0)
        if confidence < 0.05:
            return distances

        h, w = depth_map.shape

        # 相机内参：根据水平 FOV 计算 fx
        # fx = w / (2 * tan(fov/2))
        fov_rad = np.radians(self.fov_horizontal)
        fx = intrinsics.get("fx", w / (2.0 * np.tan(fov_rad / 2.0))) if intrinsics else w / (2.0 * np.tan(fov_rad / 2.0))
        cx = intrinsics.get("cx", w / 2.0) if intrinsics else w / 2.0

        # 地面排除范围（行索引）
        row_start = int(h * self.ground_exclude_top)
        row_end = int(h * self.ground_exclude_bottom)
        row_start = max(0, min(row_start, h - 1))
        row_end = max(row_start + 1, min(row_end, h))

        # 在有效范围内取每列最小深度
        scan_region = depth_map[row_start:row_end, :]
        min_depth_per_col = np.min(scan_region, axis=0)

        # 裁剪深度范围
        min_depth_per_col = np.clip(min_depth_per_col, 0.1, self.max_distance)

        # 将每列映射到角度 bins
        for u in range(w):
            depth = min_depth_per_col[u]
            if depth >= self.max_distance:
                continue

            # 计算角度（相对于光心）
            angle_rad = np.arctan2(u - cx, fx)

            # 映射到 [0, num_bins-1]
            angle_normalized = (angle_rad + np.pi) / (2 * np.pi)
            idx = int(angle_normalized * self.num_bins)
            idx = np.clip(idx, 0, self.num_bins - 1)

            # 取最小深度（障碍物取最近）
            if depth < distances[idx]:
                distances[idx] = depth

        return distances

    def _fuse_temporal(self) -> np.ndarray:
        """
        多帧时序融合
        
        指数衰减加权：新帧权重高，旧帧权重按 decay_factor 衰减。
        障碍物取最近原则：对每个角度，保留历史中最小的深度值，
        但用加权平均平滑噪声。
        """
        if not self.polar_buffer:
            return np.full(self.num_bins, self.max_distance, dtype=np.float32)

        # 初始化为最新帧
        fused = np.array(self.polar_buffer[-1])

        # 从新到旧融合
        weight = 1.0
        for i in range(len(self.polar_buffer) - 2, -1, -1):
            weight *= self.decay_factor
            prev_frame = self.polar_buffer[i]

            # 如果历史帧有更近距离，加权融合
            mask = prev_frame < fused
            # 加权平均：新帧权重 (1-weight)，旧帧权重 weight
            fused[mask] = prev_frame[mask] * weight + fused[mask] * (1 - weight)

        return fused

    def _get_closest(self, distances: np.ndarray) -> Tuple[float, float]:
        """获取最近障碍物"""
        finite_mask = distances < self.max_distance
        if not np.any(finite_mask):
            return self.max_distance, 0.0

        valid_distances = distances[finite_mask]
        min_dist = float(np.min(valid_distances))
        min_idx = np.argmin(distances)
        angle_deg = float(np.degrees(self.angles[min_idx]))

        # 归一化到 [-180, 180]
        if angle_deg > 180:
            angle_deg -= 360

        return min_dist, angle_deg

    def reset(self) -> None:
        """重置缓冲区"""
        self.polar_buffer.clear()
