"""
U-Net 语义分割模块（框架版）

接口与 TraditionalSegmenter 保持一致，等王冠智训练好权重后直接替换实现。

预期功能：
- 输入：RGB 图像 [H, W, 3]
- 输出：像素级语义标签 [H, W]，每个像素标注为：
    0 = 背景
    1 = 障碍物
    2 = 同伴无人机
- 特征点语义：从像素标签采样得到每个特征点的标签

当前状态：框架已搭建，权重加载为 placeholder，
使用 TraditionalSegmenter 作为 fallback。
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ht26_vision.config import SEGMENTATION_CONFIG


# ============================================================================
# U-Net 网络定义（标准实现）
# ============================================================================

class DoubleConv(nn.Module):
    """(Conv3x3 + BN + ReLU) x 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """MaxPool + DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsample + DoubleConv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不匹配
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net 语义分割网络
    
    输入: [B, 3, H, W] RGB 图像
    输出: [B, num_classes, H, W]  logits
    """

    def __init__(self, n_channels=3, n_classes=3, bilinear=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


# ============================================================================
# U-Net 分割器（对外接口）
# ============================================================================

class UNetSegmenter:
    """
    U-Net 语义分割器
    
    对外接口与 TraditionalSegmenter 保持一致：
    - segment(points, flow_vectors, depths) -> (labels, segment_info)
    
    额外能力：
    - predict_image(image) -> pixel_labels [H, W]
    """

    # 语义标签定义
    LABEL_BACKGROUND = 0
    LABEL_OBSTACLE = 1
    LABEL_DRONE = 2

    LABEL_NAMES = {
        0: "background",
        1: "obstacle",
        2: "drone",
    }

    def __init__(
        self,
        model_path: str = None,
        device: str = "cpu",
        input_size: Tuple[int, int] = (320, 240),
        fallback_to_clustering: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_size = input_size  # (W, H)
        self.fallback_to_clustering = fallback_to_clustering

        self.model: Optional[UNet] = None
        self._has_weights = False

        # 尝试加载权重
        if model_path is not None:
            self._load_weights(model_path)

        # fallback 聚类器
        if fallback_to_clustering:
            from .segmentation import TraditionalSegmenter
            self._fallback = TraditionalSegmenter(
                method=SEGMENTATION_CONFIG["method"],
                n_clusters=SEGMENTATION_CONFIG["n_clusters"],
            )
        else:
            self._fallback = None

        print(f"[UNetSegmenter] 初始化完成 (weights_loaded={self._has_weights}, device={self.device})")

    def _load_weights(self, model_path: str) -> None:
        """加载 U-Net 权重"""
        import os
        from pathlib import Path

        path = Path(model_path)
        if not path.exists():
            print(f"[UNetSegmenter] ⚠️ 权重文件不存在: {path}")
            return

        try:
            self.model = UNet(n_channels=3, n_classes=3, bilinear=True)
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            self._has_weights = True
            print(f"[UNetSegmenter] ✅ 权重加载成功: {path}")
        except Exception as e:
            print(f"[UNetSegmenter] ⚠️ 权重加载失败: {e}")
            self.model = None
            self._has_weights = False

    def predict_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        对整张图像进行语义分割预测
        
        Args:
            image: RGB 图像 [H, W, 3] (uint8)
        
        Returns:
            pixel_labels: [H, W] int 数组，每个像素的语义标签
        """
        if not self._has_weights or self.model is None:
            return None

        import torchvision.transforms as transforms

        # 预处理
        h, w = image.shape[:2]
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=1)
            labels = torch.argmax(probs, dim=1)
            labels = labels.squeeze().cpu().numpy()

        # resize 回原始尺寸
        if labels.shape != (h, w):
            labels = cv2.resize(
                labels.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)

        return labels

    def segment(
        self,
        points: np.ndarray,
        flow_vectors: np.ndarray,
        depths: np.ndarray = None,
        image: np.ndarray = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        对特征点进行语义分割
        
        如果 U-Net 权重已加载且有输入图像，使用 U-Net 像素级分割；
        否则 fallback 到 TraditionalSegmenter（K-means/DBSCAN 聚类）。
        
        Args:
            points: 像素坐标 [N, 2]
            flow_vectors: 光流向量 [N, 2]
            depths: 深度值 [N]（可选）
            image: 原始 RGB 图像 [H, W, 3]（U-Net 需要）
        
        Returns:
            labels: 特征点语义标签 [N]
            segment_info: 分割统计信息
        """
        # 尝试使用 U-Net
        if self._has_weights and image is not None:
            pixel_labels = self.predict_image(image)
            if pixel_labels is not None:
                # 从像素标签采样特征点标签
                labels = self._sample_labels(pixel_labels, points)
                segment_info = self._analyze_from_pixel_labels(
                    pixel_labels, labels, points, flow_vectors, depths
                )
                return labels, segment_info

        # Fallback 到聚类
        if self._fallback is not None:
            print("[UNetSegmenter] 使用 fallback 聚类分割")
            return self._fallback.segment(points, flow_vectors, depths)

        # 最后的 fallback：全部分为背景
        labels = np.zeros(len(points), dtype=int)
        return labels, {"fallback": {"label": 0, "n_points": len(points)}}

    def _sample_labels(
        self,
        pixel_labels: np.ndarray,
        points: np.ndarray,
    ) -> np.ndarray:
        """从像素标签采样特征点标签"""
        h, w = pixel_labels.shape
        xs = np.clip(points[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(points[:, 1], 0, h - 1).astype(np.int32)
        return pixel_labels[ys, xs]

    def _analyze_from_pixel_labels(
        self,
        pixel_labels: np.ndarray,
        point_labels: np.ndarray,
        points: np.ndarray,
        flow_vectors: np.ndarray,
        depths: np.ndarray = None,
    ) -> Dict:
        """从像素级分割结果分析统计信息"""
        segment_info = {}

        for label in [0, 1, 2]:
            mask = point_labels == label
            n_points = int(np.sum(mask))
            if n_points == 0:
                continue

            info = {
                "label": label,
                "name": self.LABEL_NAMES.get(label, f"class_{label}"),
                "n_points": n_points,
            }

            if n_points > 0:
                seg_points = points[mask]
                seg_flow = flow_vectors[mask]
                info["centroid"] = np.mean(seg_points, axis=0).tolist()
                info["avg_flow_magnitude"] = float(
                    np.mean(np.linalg.norm(seg_flow, axis=1))
                )

                if depths is not None:
                    seg_depths = depths[mask]
                    info["avg_depth"] = float(np.mean(seg_depths))
                    info["min_depth"] = float(np.min(seg_depths))

                # 像素级统计
                pixel_mask = pixel_labels == label
                info["pixel_ratio"] = float(np.mean(pixel_mask))

            segment_info[f"segment_{label}"] = info

        return segment_info

    def identify_background(self, labels: np.ndarray, segment_info: Dict) -> int:
        """识别背景标签（U-Net 中背景固定为 0）"""
        if self._has_weights:
            return self.LABEL_BACKGROUND
        # fallback 时委托给聚类器
        if self._fallback is not None:
            return self._fallback.identify_background(labels, segment_info)
        return 0

    def visualize_segmentation(
        self,
        pixel_labels: np.ndarray,
        image: np.ndarray = None,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        可视化语义分割结果
        
        Returns:
            叠加了语义颜色的图像
        """
        # 颜色映射
        colors = np.array([
            [0, 0, 0],       # 背景 = 黑
            [0, 0, 255],     # 障碍物 = 红
            [0, 255, 0],     # 同伴无人机 = 绿
        ], dtype=np.uint8)

        h, w = pixel_labels.shape
        seg_color = colors[np.clip(pixel_labels, 0, 2)]

        if image is not None:
            # 叠加
            vis = cv2.addWeighted(image, 1 - alpha, seg_color, alpha, 0)
        else:
            vis = seg_color

        return vis

    def get_status(self) -> Dict:
        return {
            "has_weights": self._has_weights,
            "device": str(self.device),
            "fallback_enabled": self._fallback is not None,
        }
