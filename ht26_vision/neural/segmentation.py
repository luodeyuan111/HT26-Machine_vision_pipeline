"""
传统聚类分割模块

替代 U-Net（权重缺失）：使用 K-means / DBSCAN 对特征点进行聚类分割
将特征点分为：背景、障碍物、同伴无人机

特征维度：
- 光流幅度
- 光流方向
- 像素位置（归一化）
- 深度值
"""

from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler


class TraditionalSegmenter:
    """
    基于光流+位置+深度的特征点聚类分割器
    
    在中期报告中，U-Net 用于识别背景/障碍物/同伴无人机。
    由于 U-Net 权重缺失，使用传统聚类作为替代方案：
    - 背景点：光流小（静止或一致运动）
    - 同伴无人机：光流中等，深度中等
    - 障碍物：光流大/不一致，深度近
    """

    def __init__(
        self,
        method: str = "kmeans",
        n_clusters: int = 3,
        eps: float = 0.5,
        min_samples: int = 5,
    ):
        self.method = method
        self.n_clusters = n_clusters
        self.eps = eps
        self.min_samples = min_samples

    def extract_features(
        self,
        points: np.ndarray,
        flow_vectors: np.ndarray,
        depths: np.ndarray = None,
    ) -> np.ndarray:
        """
        提取聚类特征
        
        Args:
            points: 像素坐标 [N, 2]
            flow_vectors: 光流向量 [N, 2]
            depths: 深度值 [N]（可选）
        
        Returns:
            features: 特征矩阵 [N, n_features]
        """
        N = points.shape[0]

        # 光流幅度和方向
        flow_magnitude = np.linalg.norm(flow_vectors, axis=1, keepdims=True)
        flow_angle = np.arctan2(flow_vectors[:, 1:2], flow_vectors[:, 0:1])

        # 归一化位置
        points_normalized = points / np.max(points, axis=0)

        # 组合特征
        feature_list = [
            flow_magnitude,      # 光流大小
            flow_angle,          # 光流方向
            points_normalized,   # 归一化位置
            np.sin(flow_angle),  # 方向正弦
            np.cos(flow_angle),  # 方向余弦
        ]

        # 如果有深度信息，加入深度特征
        if depths is not None and len(depths) == N:
            depth_feature = depths.reshape(-1, 1)
            # 深度倒数（更近的物体更重要）
            inv_depth = 1.0 / np.clip(depth_feature, 0.1, 100.0)
            feature_list.extend([depth_feature, inv_depth])

        features = np.hstack(feature_list)

        # 标准化
        if N > 1:
            scaler = StandardScaler()
            features = scaler.fit_transform(features)

        return features

    def segment(
        self,
        points: np.ndarray,
        flow_vectors: np.ndarray,
        depths: np.ndarray = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        执行分割
        
        Returns:
            labels: 分割标签 [N]
            segment_info: 分割统计信息
        """
        if len(points) < self.n_clusters:
            labels = np.zeros(len(points), dtype=int)
            return labels, {"fallback": {"label": 0, "n_points": len(points)}}

        features = self.extract_features(points, flow_vectors, depths)

        if self.method == "kmeans":
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features)
        elif self.method == "dbscan":
            dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)
            labels = dbscan.fit_predict(features)
        else:
            raise ValueError(f"不支持的聚类方法: {self.method}")

        segment_info = self._analyze_segments(labels, points, flow_vectors, depths)

        return labels, segment_info

    def _analyze_segments(
        self,
        labels: np.ndarray,
        points: np.ndarray,
        flow_vectors: np.ndarray,
        depths: np.ndarray = None,
    ) -> Dict:
        """分析分割结果"""
        unique_labels = np.unique(labels)
        segment_info = {}

        for label in unique_labels:
            if label == -1:  # DBSCAN 噪声
                continue

            mask = labels == label
            n_points = int(np.sum(mask))
            if n_points < 5:
                continue

            seg_points = points[mask]
            seg_flow = flow_vectors[mask]
            avg_flow_mag = float(np.mean(np.linalg.norm(seg_flow, axis=1)))

            info = {
                "label": int(label),
                "n_points": n_points,
                "centroid": np.mean(seg_points, axis=0).tolist(),
                "avg_flow_magnitude": avg_flow_mag,
            }

            if depths is not None:
                seg_depths = depths[mask]
                info["avg_depth"] = float(np.mean(seg_depths))
                info["min_depth"] = float(np.min(seg_depths))

            segment_info[f"segment_{label}"] = info

        return segment_info

    def identify_background(
        self,
        labels: np.ndarray,
        segment_info: Dict,
    ) -> int:
        """
        识别背景标签
        
        启发式规则：光流最小的簇为背景
        """
        min_flow = float("inf")
        bg_label = 0

        for key, info in segment_info.items():
            if "avg_flow_magnitude" in info:
                if info["avg_flow_magnitude"] < min_flow:
                    min_flow = info["avg_flow_magnitude"]
                    bg_label = info["label"]

        return bg_label
