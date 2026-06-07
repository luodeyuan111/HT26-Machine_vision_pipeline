"""
RAFT 光流处理器封装

适配实体无人机环境：
- CPU 运行（减少迭代次数提速）
- QVGA 输入直接处理（无需 resize，RAFT 支持任意分辨率）
- 特征点提取：网格采样 + 幅度过滤
- 最大光流幅度限制（QVGA 下约减半）

后端策略：
1. 优先使用 torchvision 内置 RAFT（无需手动下载权重）
2. 如果本地有 raft-things.pth，回退到原始 Princeton RAFT
"""

import os
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch


class FlowProcessor:
    """
    RAFT 光流处理器

    自动选择后端：
    - torchvision RAFT: 权重自动从 pytorch.org 下载
    - Princeton RAFT: 需要 models/raft-things.pth
    """

    def __init__(
        self,
        model_path: str = "models/raft-things.pth",
        iterations: int = 12,
        mixed_precision: bool = False,
        small_model: bool = False,
        alternate_corr: bool = False,
        use_gpu: bool = False,
    ):
        self.config = {
            "model_path": model_path,
            "iterations": iterations,
            "mixed_precision": mixed_precision,
            "small_model": small_model,
            "alternate_corr": alternate_corr,
            "use_gpu": use_gpu,
        }

        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        )

        self.model_path = Path(model_path)
        self._backend = None  # "torchvision" or "princeton"
        self._flow_viz = None
        self._InputPadder = None

        # 延迟加载模型
        self.raft_model = None
        self._load_model()

        print(f"[FlowProcessor] RAFT 初始化完成 (后端: {self._backend}, 设备: {self.device}, 迭代: {iterations})")

    def _load_model(self) -> None:
        """加载 RAFT 模型，优先 torchvision 内置版"""
        # 策略1：优先 torchvision 内置 RAFT（无需手动权重）
        try:
            from torchvision.models.optical_flow import raft_large, raft_small

            if self.config.get("small_model", False):
                self.raft_model = raft_small(weights="DEFAULT")
            else:
                self.raft_model = raft_large(weights="DEFAULT")

            self.raft_model = self.raft_model.to(self.device).eval()
            self._backend = "torchvision"
            print(f"[FlowProcessor] 使用 torchvision 内置 RAFT (small={self.config.get('small_model', False)})")
            return
        except Exception as e:
            print(f"[FlowProcessor] torchvision RAFT 加载失败: {e}")

        # 策略2：原始 Princeton RAFT（需要本地权重文件）
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"RAFT 权重文件缺失！\n"
                f"  期望路径: {self.model_path.absolute()}\n"
                f"  已尝试 torchvision 内置 RAFT 但失败。\n"
                f"  建议: 检查网络连接，让 torchvision 自动下载权重；\n"
                f"  或手动下载原始权重放置到上述路径。"
            )

        self._load_princeton_raft()

    def _load_princeton_raft(self) -> None:
        """加载原始 Princeton RAFT"""
        raft_code_paths = [
            self.model_path.parent.parent / "RAFT",
            self.model_path.parent / "RAFT",
            Path("models/RAFT"),
        ]
        for p in raft_code_paths:
            if p.exists() and str(p) not in os.sys.path:
                os.sys.path.insert(0, str(p))

        try:
            from core.raft import RAFT
            from core.utils.utils import InputPadder
            from core.utils import flow_viz
        except ImportError:
            try:
                from raft import RAFT
                from raft.utils.utils import InputPadder
                from raft.utils import flow_viz
            except ImportError as e:
                raise ImportError(
                    f"无法导入 Princeton RAFT。请确保 RAFT 源码已放置在正确位置。\n"
                    f"  尝试过的路径: {[str(p) for p in raft_code_paths]}\n"
                    f"  原始错误: {e}"
                )

        self._flow_viz = flow_viz
        self._InputPadder = InputPadder

        class Args:
            def __init__(self, config):
                self.small = config.get("small_model", False)
                self.mixed_precision = config.get("mixed_precision", False)
                self.alternate_corr = config.get("alternate_corr", False)
                self.dropout = 0
                self.corr_levels = 4
                self.corr_radius = 4

            def __contains__(self, key):
                return hasattr(self, key)

            def get(self, key, default=None):
                return getattr(self, key, default)

        args = Args(self.config)
        self.raft_model = torch.nn.DataParallel(RAFT(args))

        ckpt = torch.load(self.model_path, map_location=self.device)
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        first_key = next(iter(state_dict.keys()))
        if first_key.startswith("module."):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        self.raft_model.load_state_dict(state_dict, strict=False)
        self.raft_model = self.raft_model.module
        self.raft_model.to(self.device)
        self.raft_model.eval()
        self._backend = "princeton"
        print(f"[FlowProcessor] 使用 Princeton RAFT (权重: {self.model_path})")

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """预处理图像为 RAFT 输入格式"""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        img_tensor = img_tensor[None].to(self.device)
        return img_tensor

    def compute_flow(
        self,
        image1: np.ndarray,
        image2: np.ndarray,
    ) -> np.ndarray:
        """
        计算两帧之间的光流

        Args:
            image1: t 时刻图像 [H, W, 3]
            image2: t+1 时刻图像 [H, W, 3]

        Returns:
            flow: 光流场 [H, W, 2]
        """
        img1_tensor = self._preprocess(image1)
        img2_tensor = self._preprocess(image2)

        with torch.no_grad():
            if self._backend == "torchvision":
                # torchvision RAFT 返回 list of flows，取最后一轮迭代结果
                flow_list = self.raft_model(img1_tensor, img2_tensor)
                flow = flow_list[-1][0]  # [2, H, W]
                flow_np = flow.permute(1, 2, 0).cpu().numpy()
            else:
                # Princeton RAFT
                padder = self._InputPadder(img1_tensor.shape)
                img1_padded, img2_padded = padder.pad(img1_tensor, img2_tensor)
                _, flow_up = self.raft_model(
                    img1_padded, img2_padded,
                    iters=self.config["iterations"],
                    test_mode=True,
                )
                flow = padder.unpad(flow_up[0])
                flow_np = flow.permute(1, 2, 0).cpu().numpy()

        return flow_np

    def extract_features(
        self,
        flow: np.ndarray,
        grid_step: int = 8,
        threshold: float = 0.5,
        max_magnitude: float = 30.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        从光流场提取特征点对

        Args:
            flow: 光流场 [H, W, 2]
            grid_step: 网格采样步长
            threshold: 最小光流幅度
            max_magnitude: 最大合理光流幅度

        Returns:
            points_t: t 时刻像素坐标 [N, 2]
            points_t1: t+1 时刻像素坐标 [N, 2]
            flow_vectors: 光流向量 [N, 2]
            mask: 有效掩码 [N]
        """
        H, W = flow.shape[:2]

        y_coords = np.arange(0, H, grid_step)
        x_coords = np.arange(0, W, grid_step)
        grid_y, grid_x = np.meshgrid(y_coords, x_coords)

        points_t = np.stack([grid_x.flatten(), grid_y.flatten()], axis=-1)
        flow_vectors = flow[grid_y.flatten(), grid_x.flatten()]
        flow_magnitudes = np.linalg.norm(flow_vectors, axis=1)

        # 过滤条件
        mask = (flow_magnitudes > threshold) & (flow_magnitudes < max_magnitude)

        points_t = points_t[mask]
        flow_vectors = flow_vectors[mask]
        points_t1 = points_t + flow_vectors

        return points_t, points_t1, flow_vectors, mask

    def visualize(self, flow: np.ndarray, image: np.ndarray = None) -> np.ndarray:
        """光流可视化"""
        if self._flow_viz is not None:
            flow_image = self._flow_viz.flow_to_image(flow)
        else:
            flow_image = self._flow_to_image_cv(flow)

        if image is not None:
            alpha = 0.7
            flow_image = cv2.addWeighted(image, 1 - alpha, flow_image, alpha, 0)
        return flow_image

    @staticmethod
    def _flow_to_image_cv(flow: np.ndarray) -> np.ndarray:
        """OpenCV 实现的光流可视化（torchvision 后端 fallback）"""
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return rgb

    def get_status(self) -> dict:
        return {
            "initialized": self.raft_model is not None,
            "backend": self._backend,
            "device": str(self.device),
            "model_path": str(self.model_path),
            "iterations": self.config["iterations"],
        }
