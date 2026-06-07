"""
HT26 无人机视觉感知系统
基于视觉感知的双目无人机环境建模

负责机器视觉处理：
- 极化障碍物信息提取
- 点云3D建模
- 基于光流估计的运动矩阵信息
- 双摄像头（前视+后视）融合
"""

__version__ = "0.1.0"

from .types import (
    EgoMotion,
    ObstaclePolarFrame,
    PolarHistoryBuffer,
    VisualState,
    PointCloud,
    NeuralOutput,
)

__all__ = [
    "EgoMotion",
    "ObstaclePolarFrame",
    "PolarHistoryBuffer",
    "VisualState",
    "PointCloud",
    "NeuralOutput",
]
