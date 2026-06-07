"""
Monodepth2 深度估计器封装

适配实体无人机环境：
- QVGA (320x240) 输入，letterbox 等比例 resize 后推理，保持几何比例
- CPU 运行（map_location='cpu'）
- 深度裁剪到 [0.1, 30] 米（实体环境近距）
- 自动检测模型文件是否存在，给出友好提示

修复（2025-05-27）：
1. 使用 letterbox（等比例 resize + 中心填充）保持原始纵横比
2. 先 resize disparity 再转 depth（官方正确做法）
"""

import os
import warnings
from pathlib import Path
from typing import Union, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms


class Monodepth2Estimator:
    """
    Monodepth2 单目深度估计器

    模型文件结构（models/mono+stereo_640x192/）：
        - encoder.pth
        - depth.pth
    """

    def __init__(
        self,
        model_path: str = "models/mono+stereo_640x192",
        input_width: int = 640,
        input_height: int = 192,
        min_depth: float = 0.1,
        max_depth: float = 30.0,
        scale_factor: float = 5.4,
        device: str = "cpu",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_width = input_width
        self.input_height = input_height
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.scale_factor = scale_factor

        self.model_path = Path(model_path)
        self._check_model_files()

        self.encoder = None
        self.depth_decoder = None
        self._load_model()

        print(f"[DepthEstimator] Monodepth2 初始化完成 (设备: {self.device})")

    def _check_model_files(self) -> None:
        encoder_path = self.model_path / "encoder.pth"
        depth_path = self.model_path / "depth.pth"
        if not encoder_path.exists() or not depth_path.exists():
            raise FileNotFoundError(
                f"Monodepth2 模型文件缺失！\n"
                f"  期望路径: {self.model_path.absolute()}\n"
                f"  需要文件: encoder.pth, depth.pth\n"
                f"  下载方式: 访问 https://github.com/nianticlabs/monodepth2\n"
                f"            下载 mono+stereo_640x192 权重到上述路径"
            )

    def _load_model(self) -> None:
        monodepth_root = self.model_path.parent
        if str(monodepth_root) not in os.sys.path:
            os.sys.path.insert(0, str(monodepth_root))

        try:
            from monodepth2.networks import ResnetEncoder, DepthDecoder
            from monodepth2.layers import disp_to_depth
        except ImportError:
            monodepth_dir = self.model_path.parent / "monodepth2"
            if str(monodepth_dir) not in os.sys.path:
                os.sys.path.insert(0, str(monodepth_dir))
            from networks import ResnetEncoder, DepthDecoder
            from layers import disp_to_depth

        self._disp_to_depth = disp_to_depth

        print(f"[DepthEstimator] 加载编码器...")
        self.encoder = ResnetEncoder(18, False)
        encoder_path = self.model_path / "encoder.pth"
        encoder_weights = torch.load(encoder_path, map_location=self.device)
        encoder_dict = {
            k: v for k, v in encoder_weights.items()
            if k in self.encoder.state_dict()
        }
        self.encoder.load_state_dict(encoder_dict)
        self.encoder.to(self.device)
        self.encoder.eval()

        print(f"[DepthEstimator] 加载深度解码器...")
        self.depth_decoder = DepthDecoder(
            num_ch_enc=self.encoder.num_ch_enc,
            scales=range(4),
        )
        depth_path = self.model_path / "depth.pth"
        depth_weights = torch.load(depth_path, map_location=self.device)
        self.depth_decoder.load_state_dict(depth_weights)
        self.depth_decoder.to(self.device)
        self.depth_decoder.eval()

    def _letterbox_preprocess(
        self, pil_image: Image.Image
    ) -> Tuple[torch.Tensor, int, int, int, int]:
        """
        Letterbox 预处理：等比例 resize + 中心填充，保持纵横比

        Returns:
            tensor: [1, 3, input_height, input_width]
            new_w, new_h: 等比例 resize 后的有效尺寸
            pad_x, pad_y: 填充偏移量
        """
        orig_w, orig_h = pil_image.size

        # 等比例缩放，使图像能放入网络输入框
        scale = min(self.input_width / orig_w, self.input_height / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        # 等比例 resize
        resized = pil_image.resize((new_w, new_h), Image.LANCZOS)

        # 中心填充到网络输入尺寸
        pad_x = (self.input_width - new_w) // 2
        pad_y = (self.input_height - new_h) // 2
        canvas = Image.new("RGB", (self.input_width, self.input_height), (128, 128, 128))
        canvas.paste(resized, (pad_x, pad_y))

        # ToTensor + Normalize（与训练时一致）
        to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensor = to_tensor(canvas).unsqueeze(0)
        return tensor, new_w, new_h, pad_x, pad_y

    def estimate(
        self,
        image: Union[np.ndarray, str],
        input_format: str = "BGR",
    ) -> np.ndarray:
        """
        估计单张图像的深度

        Args:
            image: numpy 数组 [H, W, 3] 或图片路径
            input_format: 输入格式 'BGR'（OpenCV 默认）或 'RGB'

        Returns:
            depth_map: 深度图 [H, W]，单位：米
        """
        # 预处理为 PIL Image
        if isinstance(image, str):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if input_format.upper() == "BGR":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image)
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")

        original_size = pil_image.size  # (width, height)
        orig_w, orig_h = original_size

        # Letterbox 预处理
        input_tensor, new_w, new_h, pad_x, pad_y = self._letterbox_preprocess(pil_image)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            features = self.encoder(input_tensor)
            outputs = self.depth_decoder(features)

            # 1. 提取 disparity（网络原始输出）
            disp = outputs[("disp", 0)]  # [1, 1, H, W]

            # 2. 裁剪出有效区域（去掉 letterbox 填充的黑边）
            disp_valid = disp[:, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w]

            # 3. 将 disparity resize 回原始图像尺寸（官方做法）
            disp_resized = torch.nn.functional.interpolate(
                disp_valid,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )

            # 4. 再转换为 depth
            _, depth = self._disp_to_depth(
                disp_resized, self.min_depth, self.max_depth
            )
            depth = depth * self.scale_factor
            depth = torch.clamp(depth, self.min_depth, self.max_depth)

            depth_np = depth.squeeze().cpu().numpy()

        return depth_np

    def visualize(self, depth_map: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        depth_normalized = np.uint8(depth_normalized)
        return cv2.applyColorMap(depth_normalized, colormap)

    def get_status(self) -> dict:
        return {
            "initialized": self.encoder is not None,
            "device": str(self.device),
            "model_path": str(self.model_path),
            "input_size": (self.input_width, self.input_height),
        }
