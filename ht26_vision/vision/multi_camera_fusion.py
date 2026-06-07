"""
双摄像头（前视+后视）障碍物融合

将两个 90° FOV 的摄像头障碍物信息融合为 360° 全覆盖表示。

坐标系：
- 前视摄像头：角度偏移 0°，覆盖 [-45°, +45°]
- 后视摄像头：角度偏移 180°，覆盖 [135°, 225°]（即 [-180°+135°, ...]）

融合策略：
- 对每个全局角度 bin，取所有摄像头中最近的有效深度
- 优先使用置信度高的摄像头数据
"""

from typing import Dict, List, Optional

import numpy as np

from ht26_vision.types import ObstaclePolarFrame, VisualState, DualCameraState, EgoMotion
from ht26_vision.config import OBSTACLE_CONFIG


class DualCameraFusion:
    """
    双摄像头障碍物融合器
    """

    def __init__(
        self,
        num_bins: int = None,
        max_depth: float = None,
    ):
        cfg = OBSTACLE_CONFIG
        self.num_bins = num_bins or cfg["num_bins"]
        self.max_depth = max_depth or cfg["max_distance"]

        # 摄像头配置
        self.cameras = {
            "front": {"offset_deg": 0, "fov_deg": 90},
            "back": {"offset_deg": 180, "fov_deg": 90},
        }

        # 全局角度数组
        self.global_angles = np.linspace(
            -np.pi, np.pi, self.num_bins, endpoint=False
        ).astype(np.float32)

    def fuse(
        self,
        front_state: Optional[VisualState],
        back_state: Optional[VisualState],
    ) -> DualCameraState:
        """
        融合双摄像头视觉状态
        
        Args:
            front_state: 前视摄像头状态
            back_state: 后视摄像头状态
        
        Returns:
            DualCameraState（包含融合后的 360° 障碍物信息）
        """
        result = DualCameraState(
            timestamp=max(
                front_state.timestamp if front_state else 0,
                back_state.timestamp if back_state else 0,
            ),
            front_state=front_state,
            back_state=back_state,
        )

        # 融合障碍物
        result.fused_obstacle = self._fuse_obstacles(front_state, back_state)

        # 选择 ego motion（取置信度高的）
        result.ego_motion = self._select_ego_motion(front_state, back_state)

        # 合并点云
        result.fused_point_cloud = self._fuse_point_clouds(front_state, back_state)

        # 质量评估
        result.quality = self._assess_quality(front_state, back_state)

        return result

    def _fuse_obstacles(
        self,
        front_state: Optional[VisualState],
        back_state: Optional[VisualState],
    ) -> ObstaclePolarFrame:
        """融合两个摄像头的障碍物信息"""
        fused_depths = np.full(self.num_bins, self.max_depth, dtype=np.float32)
        safety_mask = np.zeros(self.num_bins, dtype=bool)
        forbidden_mask = np.zeros(self.num_bins, dtype=bool)

        camera_frames = []
        if front_state and front_state.obstacle_frame:
            camera_frames.append(("front", front_state.obstacle_frame))
        if back_state and back_state.obstacle_frame:
            camera_frames.append(("back", back_state.obstacle_frame))

        for cam_name, frame in camera_frames:
            offset_deg = self.cameras[cam_name]["offset_deg"]
            offset_rad = np.radians(offset_deg)

            # 将该摄像头的角度映射到全局坐标系
            camera_depths, camera_coverage = self._map_camera_to_global(
                frame.depths, frame.angles, offset_rad
            )

            # 对每个全局 bin，取最近的有效深度
            valid = (camera_depths < self.max_depth) & (camera_depths > 0)
            update_mask = valid & (camera_depths < fused_depths)
            fused_depths[update_mask] = camera_depths[update_mask]

            # 融合安全掩码
            if frame.safety_mask is not None:
                mapped_safety = self._map_mask_to_global(
                    frame.safety_mask, frame.angles, offset_rad
                )
                safety_mask |= mapped_safety

        # 计算最近障碍物
        closest_idx = np.argmin(fused_depths)
        closest_angle = float(np.degrees(self.global_angles[closest_idx]))
        closest_depth = float(fused_depths[closest_idx])

        # 归一化角度到 [-180, 180]
        if closest_angle > 180:
            closest_angle -= 360

        coverage_ratio = float(np.mean(fused_depths < self.max_depth))

        return ObstaclePolarFrame(
            angles=self.global_angles,
            depths=fused_depths,
            safety_mask=safety_mask,
            forbidden_mask=forbidden_mask,
            closest_angle=closest_angle,
            closest_depth=closest_depth,
            coverage_ratio=coverage_ratio,
            n_clusters=len(camera_frames),
        )

    def _map_camera_to_global(
        self,
        camera_depths: np.ndarray,
        camera_angles: np.ndarray,
        angle_offset_rad: float,
    ) -> tuple:
        """将摄像头局部角度映射到全局 360° 坐标系"""
        global_depths = np.full(self.num_bins, self.max_depth, dtype=np.float32)
        coverage = np.zeros(self.num_bins, dtype=np.float32)

        if len(camera_angles) == 0 or len(camera_depths) == 0:
            return global_depths, coverage

        shifted_angles = camera_angles + angle_offset_rad

        for i, global_angle in enumerate(self.global_angles):
            angle_diff = np.abs(shifted_angles - global_angle)
            angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)

            min_idx = np.argmin(angle_diff)
            if angle_diff[min_idx] < np.pi / len(camera_angles):
                global_depths[i] = camera_depths[min_idx]
                coverage[i] = 1.0

        return global_depths, coverage

    def _map_mask_to_global(
        self,
        camera_mask: np.ndarray,
        camera_angles: np.ndarray,
        angle_offset_rad: float,
    ) -> np.ndarray:
        """将摄像头的布尔掩码映射到全局坐标系"""
        global_mask = np.zeros(self.num_bins, dtype=bool)

        if len(camera_angles) == 0 or len(camera_mask) == 0:
            return global_mask

        shifted_angles = camera_angles + angle_offset_rad

        for i, global_angle in enumerate(self.global_angles):
            angle_diff = np.abs(shifted_angles - global_angle)
            angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)

            min_idx = np.argmin(angle_diff)
            if angle_diff[min_idx] < np.pi / len(camera_angles):
                global_mask[i] = camera_mask[min_idx]

        return global_mask

    def _select_ego_motion(
        self,
        front_state: Optional[VisualState],
        back_state: Optional[VisualState],
    ) -> Optional[EgoMotion]:
        """选择置信度更高的 ego motion"""
        front_motion = front_state.ego_motion if front_state else None
        back_motion = back_state.ego_motion if back_state else None

        if front_motion is None:
            return back_motion
        if back_motion is None:
            return front_motion

        return front_motion if front_motion.confidence >= back_motion.confidence else back_motion

    def _fuse_point_clouds(
        self,
        front_state: Optional[VisualState],
        back_state: Optional[VisualState],
    ):
        """合并两个摄像头的点云"""
        from ht26_vision.types import PointCloud

        clouds = []
        if front_state and front_state.point_cloud:
            clouds.append(front_state.point_cloud)
        if back_state and back_state.point_cloud:
            # 后视点云需要旋转 180°
            rotated = back_state.point_cloud.points.copy()
            rotated[:, 0] *= -1  # X 反向
            rotated[:, 2] *= -1  # Z 反向
            clouds.append(PointCloud(points=rotated))

        if not clouds:
            return None

        all_points = np.vstack([c.points for c in clouds])
        return PointCloud(points=all_points).voxel_downsample(0.05)

    def _assess_quality(
        self,
        front_state: Optional[VisualState],
        back_state: Optional[VisualState],
    ) -> Dict:
        """评估融合质量"""
        quality = {}
        if front_state:
            quality["front_confidence"] = front_state.quality.get("overall_confidence", 0)
        if back_state:
            quality["back_confidence"] = back_state.quality.get("overall_confidence", 0)
        return quality
