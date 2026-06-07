"""
系统配置管理

所有路径、参数、阈值集中管理，便于实体无人机环境调试
"""

import os
from pathlib import Path
from typing import Dict, Any

# ========== 项目根目录 ==========
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

# ========== 摄像头配置 ==========
# 摄像头配置（示例值，请根据实际硬件环境修改）
# 默认使用示例 IP，实际部署时替换为真实摄像头地址

ACTIVE_CAMERA = {
    "ip": "192.168.1.100",
    "port": 81,
    "capture_endpoint": "/capture",
}

# 逻辑视角定义（交互式采集时给照片打标签用）
VIEW_DIRECTIONS = {
    "front": {"name": "前视", "angle_offset_deg": 0, "fov_horizontal_deg": 90.0},
    "back":  {"name": "后视", "angle_offset_deg": 180, "fov_horizontal_deg": 90.0},
    "left":  {"name": "左视", "angle_offset_deg": -90, "fov_horizontal_deg": 90.0},
    "right": {"name": "右视", "angle_offset_deg": 90, "fov_horizontal_deg": 90.0},
}

# 保留旧版 CAMERAS 以保持向后兼容
CAMERAS = {
    "front": {
        "name": "前视摄像头",
        "url": f"http://{ACTIVE_CAMERA['ip']}:{ACTIVE_CAMERA['port']}/stream",
        "ip": f"{ACTIVE_CAMERA['ip']}:{ACTIVE_CAMERA['port']}",
        "angle_offset_deg": 0,
        "fov_horizontal_deg": 90.0,
    },
    "back": {
        "name": "后视摄像头",
        "url": f"http://{ACTIVE_CAMERA['ip']}:{ACTIVE_CAMERA['port']}/stream",
        "ip": f"{ACTIVE_CAMERA['ip']}:{ACTIVE_CAMERA['port']}",
        "angle_offset_deg": 180,
        "fov_horizontal_deg": 90.0,
    },
}

# ========== 图像配置 ==========
IMAGE_CONFIG = {
    "width": 320,
    "height": 240,
    "fps_target": 15,
    "format": "JPEG",
}

# ========== Monodepth2 配置 ==========
# 注意：模型需要自行下载放置到 models/ 目录
# 下载地址：https://github.com/nianticlabs/monodepth2
# 推荐使用 mono+stereo_640x192 或 mono_640x192
DEPTH_CONFIG = {
    "enabled": True,
    "model_path": str(MODELS_DIR / "mono+stereo_640x192"),
    "input_width": 640,   # Monodepth2 训练尺寸
    "input_height": 192,  # Monodepth2 训练尺寸
    "min_depth": 0.1,
    "max_depth": 30.0,    # 实体环境最大有效深度（室内/近距）
    "scale_factor": 5.4,  # 深度缩放因子（需根据实际标定调整）
    "device": "cpu",      # AMD GPU 不支持 Windows CUDA
}

# ========== RAFT 光流配置 ==========
# 下载地址：https://github.com/princeton-vl/RAFT
# 权重文件：raft-things.pth
FLOW_CONFIG = {
    "enabled": True,
    "model_path": str(MODELS_DIR / "raft-things.pth"),
    "iterations": 12,     # CPU 运行减少迭代次数以提速
    "mixed_precision": False,
    "small_model": False,
    "alternate_corr": False,
    "use_gpu": False,     # CPU 运行
}

# ========== 特征提取配置 ==========
FEATURE_CONFIG = {
    "grid_step": 8,                   # 特征点网格采样步长（QVGA 下适当增大）
    "flow_magnitude_threshold": 0.5,  # 最小光流幅度
    "max_flow_magnitude": 30.0,       # 最大合理光流幅度（QVGA 下约减半）
    "min_features": 20,               # 最少特征点数
}

# ========== 聚类分割配置 ==========
# 替代 U-Net：使用 K-means/DBSCAN 对特征点进行聚类
# 识别背景/障碍物/同伴无人机
SEGMENTATION_CONFIG = {
    "enabled": True,
    "method": "kmeans",  # "kmeans" 或 "dbscan"
    "n_clusters": 3,     # 背景、障碍物、同伴无人机
    "eps": 0.5,
    "min_samples": 5,
}

# ========== U-Net 语义分割配置 ==========
# 当前状态：框架已搭建，等待权重训练完成
UNET_CONFIG = {
    "enabled": False,           # 权重准备好后改为 True
    "model_path": "models/unet_ht26.pth",  # 训练好的权重路径
    "device": "cpu",
    "input_width": 320,
    "input_height": 240,
    "num_classes": 3,           # 背景、障碍物、同伴无人机
    "fallback_to_clustering": True,  # 权重缺失时使用聚类 fallback
}

# ========== 极化障碍物配置 ==========
OBSTACLE_CONFIG = {
    "num_bins": 72,           # 360° 分 72 份，每份 5°
    "max_distance": 15.0,     # 最大有效距离（米）
    "safety_distance": 2.0,   # 安全距离阈值
    "history_size": 5,        # 时序融合缓冲区大小
    "decay_factor": 0.7,      # 历史帧衰减因子
    # 地面干扰排除：只取图像 30%~80% 高度范围（QVGA 下约 72 像素有效高度）
    "ground_exclude_top": 0.30,
    "ground_exclude_bottom": 0.80,
}

# ========== 位姿估计配置 ==========
POSE_CONFIG = {
    "enabled": True,
    "method": "ransac",
    "ransac_threshold": 0.5,
    "ransac_iterations": 500,  # CPU 下减少迭代
    "min_points": 15,
    "min_inlier_ratio": 0.3,
    "depth_min": 0.3,
    "depth_max": 20.0,
    # 相机内参：QVGA 下估算（需根据实际摄像头标定调整）
    "fx": 320.0,
    "fy": 320.0,
    "cx": 160.0,  # width / 2
    "cy": 120.0,  # height / 2
    "smooth_velocity": 0.6,
}

# ========== 点云配置 ==========
POINT_CLOUD_CONFIG = {
    "enabled": True,
    "max_points": 5000,       # 单帧最大点云数量（QVGA 下控制数量）
    "depth_sample_step": 4,   # 深度图采样步长（QVGA 下每隔4像素取一个点）
    "voxel_size": 0.05,       # 体素滤波大小（米）
}

# ========== 可视化配置 ==========
VIS_CONFIG = {
    "enabled": True,
    "show_display": True,
    "save_results": False,
    "output_dir": str(DATA_DIR / "output"),
}


def get_full_config() -> Dict[str, Any]:
    """获取完整配置字典"""
    return {
        "cameras": CAMERAS,
        "image": IMAGE_CONFIG,
        "depth": DEPTH_CONFIG,
        "flow": FLOW_CONFIG,
        "feature": FEATURE_CONFIG,
        "segmentation": SEGMENTATION_CONFIG,
        "obstacle": OBSTACLE_CONFIG,
        "pose": POSE_CONFIG,
        "point_cloud": POINT_CLOUD_CONFIG,
        "visualization": VIS_CONFIG,
    }


def check_model_files() -> Dict[str, bool]:
    """检查模型文件是否存在，返回状态字典"""
    status = {}

    # Monodepth2
    depth_path = Path(DEPTH_CONFIG["model_path"])
    status["monodepth2_encoder"] = (depth_path / "encoder.pth").exists()
    status["monodepth2_depth"] = (depth_path / "depth.pth").exists()

    # RAFT
    raft_path = Path(FLOW_CONFIG["model_path"])
    status["raft"] = raft_path.exists()

    return status


def print_config():
    """打印当前配置"""
    print("=" * 60)
    print("HT26 视觉感知系统配置")
    print("=" * 60)
    print(f"\n摄像头:")
    for name, cfg in CAMERAS.items():
        print(f"  {name}: {cfg['name']} @ {cfg['url']}")
    print(f"\n图像分辨率: {IMAGE_CONFIG['width']}x{IMAGE_CONFIG['height']}")
    print(f"\n深度估计:")
    print(f"  模型路径: {DEPTH_CONFIG['model_path']}")
    print(f"  设备: {DEPTH_CONFIG['device']}")
    print(f"\n光流估计:")
    print(f"  模型路径: {FLOW_CONFIG['model_path']}")
    print(f"  迭代次数: {FLOW_CONFIG['iterations']}")
    print(f"\n极化障碍物:")
    print(f"  角度 bins: {OBSTACLE_CONFIG['num_bins']}")
    print(f"  安全距离: {OBSTACLE_CONFIG['safety_distance']}m")
    print(f"  地面排除: {OBSTACLE_CONFIG['ground_exclude_top']*100:.0f}%-{OBSTACLE_CONFIG['ground_exclude_bottom']*100:.0f}%")
    print(f"\n模型文件状态:")
    for name, exists in check_model_files().items():
        status = "✅" if exists else "❌"
        print(f"  {status} {name}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
