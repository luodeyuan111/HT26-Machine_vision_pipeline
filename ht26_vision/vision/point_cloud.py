"""
点云 3D 建模

从深度图反投影到 3D 空间，结合光流进行动态更新。

反投影公式（针孔相机模型）：
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = depth

QVGA 适配：
- 采样步长控制点云数量（默认每隔 4 像素取一个点）
- 体素下采样减少冗余
- 深度置信度过滤
"""

from typing import Dict, List, Optional

import numpy as np

from ht26_vision.types import NeuralOutput, PointCloud
from ht26_vision.config import POINT_CLOUD_CONFIG


class PointCloudBuilder:
    """
    3D 点云构建器
    
    从单帧深度图构建点云，支持：
    - 深度范围过滤
    - 体素下采样
    - 语义标签着色
    """

    def __init__(
        self,
        max_points: int = None,
        depth_sample_step: int = None,
        voxel_size: float = None,
    ):
        cfg = POINT_CLOUD_CONFIG
        self.max_points = max_points or cfg["max_points"]
        self.depth_sample_step = depth_sample_step or cfg["depth_sample_step"]
        self.voxel_size = voxel_size or cfg["voxel_size"]

    def build(
        self,
        neural_output: NeuralOutput,
        intrinsics: Optional[Dict] = None,
    ) -> PointCloud:
        """
        从神经网络输出构建点云
        
        Args:
            neural_output: NeuralOutput
            intrinsics: 相机内参 {'fx', 'fy', 'cx', 'cy'}
        
        Returns:
            PointCloud
        """
        depth_map = neural_output.depth_maps.get("depth_t")
        if depth_map is None:
            return PointCloud(points=np.empty((0, 3), dtype=np.float32))

        h, w = depth_map.shape

        # 相机内参
        if intrinsics is None:
            fx = fy = 320.0
            cx = w / 2.0
            cy = h / 2.0
        else:
            fx = intrinsics.get("fx", 320.0)
            fy = intrinsics.get("fy", 320.0)
            cx = intrinsics.get("cx", w / 2.0)
            cy = intrinsics.get("cy", h / 2.0)

        # 采样网格
        step = self.depth_sample_step
        v_coords = np.arange(0, h, step)
        u_coords = np.arange(0, w, step)
        u_grid, v_grid = np.meshgrid(u_coords, v_coords)

        # 采样深度
        depths = depth_map[v_grid, u_grid].flatten()

        # 过滤无效深度
        valid_mask = (depths > 0.1) & (depths < 30.0)
        u_valid = u_grid.flatten()[valid_mask]
        v_valid = v_grid.flatten()[valid_mask]
        z_valid = depths[valid_mask]

        # 反投影到 3D
        # 注意：图像坐标系 v 向下为正，3D 空间 Y 向上为正，所以取负
        x = (u_valid - cx) * z_valid / fx
        y = -(v_valid - cy) * z_valid / fy
        z = z_valid

        points = np.stack([x, y, z], axis=-1).astype(np.float32)

        # 如果有点云颜色需求，可以在这里添加
        colors = None
        labels = None

        # 限制最大点数
        if len(points) > self.max_points:
            indices = np.random.choice(len(points), self.max_points, replace=False)
            points = points[indices]
            if colors is not None:
                colors = colors[indices]
            if labels is not None:
                labels = labels[indices]

        point_cloud = PointCloud(points=points, colors=colors, labels=labels)

        # 体素下采样
        if len(points) > 100:
            point_cloud = point_cloud.voxel_downsample(self.voxel_size)

        return point_cloud

    def build_from_flow_points(
        self,
        neural_output: NeuralOutput,
        intrinsics: Optional[Dict] = None,
    ) -> PointCloud:
        """
        从光流特征点构建稀疏点云
        
        只对运动特征点反投影，速度更快，适合实时使用。
        """
        depth_map = neural_output.depth_maps.get("depth_t")
        points_2d = neural_output.feature_points.get("points_t")

        if depth_map is None or points_2d is None or len(points_2d) == 0:
            return PointCloud(points=np.empty((0, 3), dtype=np.float32))

        h, w = depth_map.shape

        # 相机内参
        if intrinsics is None:
            fx = fy = 320.0
            cx = w / 2.0
            cy = h / 2.0
        else:
            fx = intrinsics.get("fx", 320.0)
            fy = intrinsics.get("fy", 320.0)
            cx = intrinsics.get("cx", w / 2.0)
            cy = intrinsics.get("cy", h / 2.0)

        # 采样深度
        xs = np.clip(points_2d[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(points_2d[:, 1], 0, h - 1).astype(np.int32)
        depths = depth_map[ys, xs]

        # 过滤
        valid_mask = (depths > 0.1) & (depths < 30.0)
        xs = xs[valid_mask]
        ys = ys[valid_mask]
        z = depths[valid_mask]

        x = (xs - cx) * z / fx
        y = -(ys - cy) * z / fy

        points_3d = np.stack([x, y, z], axis=-1).astype(np.float32)

        return PointCloud(points=points_3d)
