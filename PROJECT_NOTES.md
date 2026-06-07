# HT26 项目笔记

## 项目概述
- **用途**：无人机视觉感知系统（双目：前视 + 后视 180°）
- **硬件**：ESP32-S3-CAM + OV3660，QVGA 320×240，JPEG 输出
- **PC**：AMD CPU 无 CUDA，PyTorch CPU 推理，约 2~4s/帧

## 关键设计决策

### 1. 触发式拍照（非视频流）
- 原因：CPU 跑 Monodepth2 + RAFT 无法实时处理视频流
- 固件端点：`GET /capture`（单帧 JPEG）+ `GET /stream`（MJPEG，调试用）
- Python 端：`TriggerCapture` / `DualCameraTriggerCapture`

### 2. RAFT 权重来源
- **不需要手动下载 `raft-things.pth`**
- 使用 `torchvision.models.optical_flow.raft_large(weights="DEFAULT")`
- 权重自动从 pytorch.org 下载（国内可访问）
- `flow_processor.py` 已适配，优先 torchvision，fallback 到原始 Princeton RAFT

### 3. 第三方代码位置
- `models/monodepth2/` — Monodepth2 源码（Niantic）
- `models/mono+stereo_640x192/` — Monodepth2 权重
- `models/RAFT/` — RAFT 源码（Princeton）
- `core_algorithms/` 已删除，全部整合到 `models/`

### 4. 已知问题 / 待办
- [ ] U-Net 权重：框架已搭建，当前 fallback 到 K-means 聚类
- [ ] 深度 scale_factor：Monodepth2 输出相对深度，需实际测量标定
- [ ] CPU 推理速度：~2-4s/帧，触发式架构已缓解
- [ ] 户外场景测试：Monodepth2 在 KITTI 室外训练，室内效果差，待户外验证

### 5. 固件烧录
- 代码在 `firmware/esp32_front/` 和 `firmware/esp32_back/`（已独立维护，不包含在本仓库中）
- 烧录说明：`firmware/烧录说明.md`
- 网络方案建议：手机热点（临时）或 随身 WiFi（推荐）

### 6. 测试脚本
- `scripts/test_with_images.py` — 用测试图跑完整 pipeline
- 输入：`data/test_images/{front,back}_{t,t1}.jpg`
- 输出：`data/output/`（深度图、光流图、障碍物极坐标图、Open3D 点云截图、PLY 点云）
- 每次运行自动清空 output 目录

## 运行环境
```bash
cd /path/to/HT26
source .venv/bin/activate
python scripts/test_with_images.py
```

## 队友分工
- **吴一坤**：ESP32 固件烧录、硬件调试
- **王冠智**：U-Net 语义分割权重训练
