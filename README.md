# HT26 无人机视觉感知系统

> 基于视觉感知的双目无人机环境建模 —— 机器视觉处理模块
>
> 负责人：任晨浩（洛）

## 简介

HT26 是一个**纯视觉处理管线**，输入 RGB 图像，输出深度图、光流场、3D 点云、障碍物极坐标映射和相机运动估计。设计目标是作为无人机环境感知的核心视觉模块，可独立运行，不依赖特定硬件平台。

核心能力：
- **单目深度估计**（Monodepth2）：从单帧图像恢复场景深度
- **光流估计**（RAFT）：计算相邻帧之间的像素运动
- **障碍物极化映射**：将深度图转换为 360° 极坐标障碍物信息
- **3D 点云生成**：从深度图反投影为稀疏/稠密点云
- **运动估计**：基于光流+深度估计相机 ego-motion
- **多视角融合**：支持前后视（或其他任意视角）融合为全局感知状态

## 📁 项目结构

```
HT26/
├── ht26_vision/              # 核心视觉处理包
│   ├── __init__.py
│   ├── config.py             # 集中配置管理（模型路径、阈值参数）
│   ├── types.py              # 核心数据类型（ObstaclePolarFrame, EgoMotion, PointCloud 等）
│   ├── pipeline.py           # 主管线：多视角图像 → 神经网络 → 视觉处理 → 融合输出
│   ├── receiver/             # 图像接收接口（HTTP 触发式捕获，可选）
│   │   ├── mjpeg_receiver.py
│   │   └── trigger_capture.py
│   ├── neural/               # 神经网络模块
│   │   ├── depth_estimator.py    # Monodepth2 封装
│   │   ├── flow_processor.py     # RAFT 封装（优先 torchvision，fallback 原始实现）
│   │   ├── segmentation.py       # K-means/DBSCAN 聚类分割
│   │   ├── unet_segmenter.py     # U-Net 语义分割框架
│   │   └── neural_perception.py  # 神经网络主模块
│   ├── vision/               # 经典视觉处理
│   │   ├── obstacle_polar.py      # 极化障碍物信息提取
│   │   ├── point_cloud.py         # 3D 点云建模
│   │   ├── motion_estimation.py   # 运动矩阵估计
│   │   └── multi_camera_fusion.py # 多摄像头融合（360°）
│   └── tests/
│       └── test_pipeline.py       # 测试脚本
├── models/                   # 模型权重存放目录
│   ├── mono+stereo_640x192/  # Monodepth2 权重（需下载）
│   ├── raft-things.pth       # RAFT 权重（可选，torchvision 优先）
│   └── unet_ht26.pth         # U-Net 权重（可选）
├── data/                     # 数据输出目录
├── scripts/                  # 实用脚本
│   ├── test_with_images.py   # 用本地测试图跑完整 pipeline
│   ├── calibrate_depth.py    # 深度标定工具
│   └── interactive_run.py    # 交互式运行
├── download_models.sh        # 一键下载/克隆模型依赖
├── requirements.txt
└── README.md
```

## 🔧 环境要求

- Python 3.8+
- PyTorch（CPU 版本即可，CUDA 可选）
- 依赖安装：
  ```bash
  pip install -r requirements.txt
  ```

## 📦 模型与第三方代码

本仓库**不包含**第三方神经网络源码和预训练权重，首次使用需要运行：

```bash
bash download_models.sh
```

该脚本会自动：
1. 下载 Monodepth2 预训练权重到 `models/mono+stereo_640x192/`
2. 克隆 Monodepth2 源码到 `models/monodepth2/`
3. 克隆 RAFT 源码到 `models/RAFT/`

**手动准备（如果脚本失败）：**

| 组件 | 来源 | 放置位置 |
|------|------|---------|
| Monodepth2 源码 | `git clone https://github.com/nianticlabs/monodepth2.git` | `models/monodepth2/` |
| Monodepth2 权重 | [Google Drive](https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_640x192.zip) | `models/mono+stereo_640x192/`（需 `encoder.pth` + `depth.pth`） |
| RAFT 源码 | `git clone https://github.com/princeton-vl/RAFT.git` | `models/RAFT/` |

> **注意**：RAFT 权重**不需要手动下载**。`flow_processor.py` 优先使用 `torchvision.models.optical_flow.raft_large(weights="DEFAULT")`，权重自动从 PyTorch 官方下载。只有 torchvision 不可用时才会回退到本地 `models/raft-things.pth`。

## 🚀 快速开始

### 1. 运行测试（本地图片）

将测试图片放入 `data/test_images/`，命名格式为 `front_t.jpg`, `front_t1.jpg`, `back_t.jpg`, `back_t1.jpg`，然后：

```bash
python scripts/test_with_images.py
```

输出保存在 `data/output/`，包括深度图、光流可视化、障碍物极坐标图、PLY 点云文件。

### 2. 作为库使用

```python
import numpy as np
from ht26_vision.pipeline import VisionPipeline

# 准备图像（BGR 格式，NumPy 数组）
front_t  = cv2.imread("front_t.jpg")
front_t1 = cv2.imread("front_t1.jpg")
back_t   = cv2.imread("back_t.jpg")
back_t1  = cv2.imread("back_t1.jpg")

# 运行管线
with VisionPipeline() as pipeline:
    result = pipeline.process_four_frames(
        front_t, front_t1,   # 前视 t 和 t+1
        back_t, back_t1,     # 后视 t 和 t+1
    )

# 极化障碍物信息
if result.fused_obstacle:
    print(f"最近障碍物: {result.fused_obstacle.closest_depth:.2f}m")
    print(f"最近角度: {result.fused_obstacle.closest_angle:.1f}°")

# 运动矩阵
if result.ego_motion:
    print(f"平移: {result.ego_motion.translation}")
    print(f"速度: {result.ego_motion.velocity}")

# 点云
if result.fused_point_cloud:
    print(f"点数: {result.fused_point_cloud.n_points}")
```

### 3. 灵活视角输入

支持任意数量和名称的视角：

```python
with VisionPipeline() as pipeline:
    result = pipeline.process_camera_dict({
        "front": (front_t, front_t1),
        "back":  (back_t, back_t1),
        "left":  (left_t, left_t1),
        "right": (right_t, right_t1),
    })
```

### 4. 检查配置与模型状态

```python
from ht26_vision.config import print_config, check_model_files

print_config()          # 打印所有配置
check_model_files()     # 检查模型文件是否存在
```

## 🧠 核心算法说明

### 极化障碍物信息

```
深度图 [H, W]
    ↓
排除地面干扰（只取 30%~80% 高度范围）
    ↓
每列取最小深度
    ↓
像素坐标 → 角度映射（arctan2(u-cx, fx)）
    ↓
按角度分 bins（默认 72 份 = 每 5°）
    ↓
时序融合（指数衰减加权，防止闪烁）
    ↓
ObstaclePolarFrame（angles + depths）
```

### 运动矩阵估计

```
光流特征点对 + 深度图
    ↓
背景点过滤（聚类/U-Net 分割）
    ↓
2D → 3D 反投影（针孔模型）
    ↓
cv2.findEssentialMat（RANSAC）
    ↓
cv2.recoverPose
    ↓
尺度恢复（深度中位数）
    ↓
速度估计（指数平滑）
    ↓
EgoMotion（R, t, v）
```

### 多摄像头融合

- 每个视角定义独立的角度偏移和水平视场角（FOV）
- 融合策略：每个全局角度 bin 取所有视角中的最小深度
- 默认配置：前视 0°、后视 180°，可扩展为任意数量视角

## ⚙️ 配置说明

所有参数集中在 `ht26_vision/config.py`：

| 配置项 | 说明 |
|--------|------|
| `DEPTH_CONFIG` | 深度模型路径、输入尺寸、深度范围、scale_factor |
| `FLOW_CONFIG` | 光流模型路径、迭代次数（CPU 建议 12） |
| `OBSTACLE_CONFIG` | 角度 bins 数、安全距离、地面排除范围 |
| `POSE_CONFIG` | 相机内参（fx, fy, cx, cy）、RANSAC 阈值 |
| `POINT_CLOUD_CONFIG` | 最大点数、采样步长、体素滤波大小 |

**深度标定**：`DEPTH_CONFIG["scale_factor"]` 是 Monodepth2 相对深度到绝对米制的缩放因子，需要通过实际测量校准。

## ⚠️ 已知问题与注意事项

1. **神经网络置信度**：Monodepth2 和 RAFT 的预训练权重对低分辨率（QVGA）图像效果可能不佳，实际使用时建议根据场景调整 `scale_factor` 和光流参数。
2. **CPU 速度**：一次处理 4 张图（2 个深度 + 1 个光流）约 4~8 秒。如需提速：减少 RAFT 迭代次数、增大特征点网格步长、使用 GPU。
3. **深度标定**：Monodepth2 输出相对深度，必须通过实际测量确定 `scale_factor`。
4. **U-Net 权重**：当前使用 K-means 聚类替代语义分割。U-Net 框架已预留，训练好权重后修改 `UNET_CONFIG["enabled"] = True` 即可切换。

## 📄 许可证与致谢

- Monodepth2：[Niantic Labs](https://github.com/nianticlabs/monodepth2)，基于 [UCL 许可证](https://github.com/nianticlabs/monodepth2/blob/master/LICENSE)
- RAFT：[Princeton Vision & Learning Lab](https://github.com/princeton-vl/RAFT)
- 本项目为大一年度项目成果，由任晨浩负责视觉管线开发。
