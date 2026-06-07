"""
Monodepth2 深度标定脚本

用法：
    # 方式1：从 ESP32 实时拍照标定
    python scripts/calibrate_depth.py --distance 2.0 --capture

    # 方式2：用已有照片标定
    python scripts/calibrate_depth.py --distance 2.0 --image data/calibrate/front_2m.jpg

    # 方式3：多距离批量标定（推荐）
    python scripts/calibrate_depth.py --batch data/calibrate/distances.json

标定原理：
    Monodepth2 输出的是相对深度（比例正确，绝对值未知）。
    scale_factor = 真实距离 / 网络输出的平均深度

注意事项：
    1. 目标墙面需要有纹理（砖墙、涂鸦、海报等），纯白/纯黑墙不行
    2. 墙面尽量垂直于相机光轴（正对相机）
    3. 墙面应占据画面中心区域的 1/3 ~ 1/2
    4. 保留地面可见，Monodepth2 需要地面作为深度参照
    5. 建议在 1.5m、3m、5m 各拍一张，取平均 scale_factor 更稳定
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ht26_vision.neural.depth_estimator import Monodepth2Estimator
from ht26_vision.config import ACTIVE_CAMERA, DEPTH_CONFIG
from ht26_vision.receiver.trigger_capture import TriggerCapture


def capture_from_esp32() -> np.ndarray:
    """从唯一可用的 ESP32 拍照"""
    capture = TriggerCapture(
        name="calib",
        ip=f"{ACTIVE_CAMERA['ip']}:{ACTIVE_CAMERA['port']}",
        capture_endpoint=ACTIVE_CAMERA.get("capture_endpoint", "/capture"),
    )
    frame = capture.capture_single()
    if frame is None:
        print(f"❌ 拍照失败: {capture.last_error}")
        sys.exit(1)
    print(f"✅ 拍照成功: {frame.shape[1]}x{frame.shape[0]}")
    return frame


def load_image(path: str) -> np.ndarray:
    """加载本地图片"""
    img = cv2.imread(path)
    if img is None:
        print(f"❌ 无法读取图片: {path}")
        sys.exit(1)
    print(f"✅ 加载图片: {img.shape[1]}x{img.shape[0]} ({path})")
    return img


def compute_depth(image: np.ndarray, estimator: Monodepth2Estimator) -> np.ndarray:
    """运行 Monodepth2 获取深度图"""
    print("  运行 Monodepth2 深度估计...")
    depth = estimator.estimate(image, input_format="BGR")
    print(f"  深度范围: {depth.min():.3f}m ~ {depth.max():.3f}m")
    return depth


def select_region(depth: np.ndarray, image: np.ndarray, auto_center: bool = True):
    """
    选择用于标定的区域

    如果 auto_center=True，自动取画面中心 40% 区域（适合墙在画面中间的情况）
    如果 auto_center=False，显示图片让用户用鼠标框选
    """
    h, w = depth.shape

    if auto_center:
        # 中心 40% 区域
        margin_x = int(w * 0.3)
        margin_y = int(h * 0.3)
        x1, y1 = margin_x, margin_y
        x2, y2 = w - margin_x, h - margin_y
        return x1, y1, x2, y2

    # 手动框选
    roi = cv2.selectROI("选择墙面区域 (按 Enter 确认，按 C 取消)", image, fromCenter=False)
    cv2.destroyWindow("选择墙面区域 (按 Enter 确认，按 C 取消)")
    if roi == (0, 0, 0, 0):
        print("❌ 未选择区域")
        sys.exit(1)
    x, y, rw, rh = roi
    return int(x), int(y), int(x + rw), int(y + rh)


def calibrate_single(
    image: np.ndarray,
    true_distance: float,
    estimator: Monodepth2Estimator,
    auto_center: bool = True,
    save_debug: bool = False,
) -> float:
    """
    单张图片标定

    Returns:
        计算出的 scale_factor
    """
    depth = compute_depth(image, estimator)
    h, w = depth.shape

    # 选择区域
    x1, y1, x2, y2 = select_region(depth, image, auto_center=auto_center)
    print(f"  标定区域: ({x1}, {y1}) - ({x2}, {y2}), 大小: {x2-x1}x{y2-y1}")

    # 提取区域深度
    region_depth = depth[y1:y2, x1:x2]

    # 过滤异常值（用中位数 ± 1.5*IQR）
    d_median = np.median(region_depth)
    q1, q3 = np.percentile(region_depth, [25, 75])
    iqr = q3 - q1
    valid_mask = (region_depth >= d_median - 1.5 * iqr) & (region_depth <= d_median + 1.5 * iqr)
    valid_depths = region_depth[valid_mask]

    mean_depth = float(np.mean(valid_depths))
    std_depth = float(np.std(valid_depths))

    print(f"  区域深度统计:")
    print(f"    中位数: {d_median:.3f}m")
    print(f"    平均值: {mean_depth:.3f}m (±{std_depth:.3f}m)")
    print(f"    有效像素: {valid_mask.sum()} / {region_depth.size}")

    # 计算 scale_factor
    current_scale = DEPTH_CONFIG.get("scale_factor", 1.0)
    raw_depth = mean_depth / current_scale  # 去掉当前 scale_factor，得到原始网络输出
    new_scale = true_distance / raw_depth

    print(f"\n  当前 scale_factor: {current_scale}")
    print(f"  网络原始输出深度: {raw_depth:.3f}")
    print(f"  真实距离: {true_distance:.3f}m")
    print(f"  ✅ 建议 scale_factor: {new_scale:.3f}")

    # 可视化
    vis = visualize_calibration(image, depth, (x1, y1, x2, y2), true_distance, mean_depth, new_scale)
    if save_debug:
        debug_path = PROJECT_ROOT / "data" / "output" / f"calib_{true_distance:.1f}m.jpg"
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), vis)
        print(f"  调试图保存至: {debug_path}")

    cv2.imshow(f"标定结果 {true_distance:.1f}m (按任意键关闭)", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return new_scale


def visualize_calibration(
    image: np.ndarray,
    depth: np.ndarray,
    roi: tuple,
    true_dist: float,
    mean_depth: float,
    new_scale: float,
) -> np.ndarray:
    """生成标定可视化图"""
    x1, y1, x2, y2 = roi
    h, w = depth.shape

    # 深度伪彩色
    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_color = cv2.applyColorMap(np.uint8(depth_norm), cv2.COLORMAP_JET)

    # 叠加原图（半透明）
    overlay = cv2.addWeighted(image, 0.3, depth_color, 0.7, 0)

    # 画标定框
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(overlay, f"ROI: {true_dist:.1f}m", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 信息面板
    panel = np.zeros((h, 300, 3), dtype=np.uint8)
    lines = [
        "=== 深度标定结果 ===",
        "",
        f"真实距离: {true_dist:.2f}m",
        f"平均深度: {mean_depth:.2f}m",
        f"当前scale: {DEPTH_CONFIG.get('scale_factor', 1.0):.2f}",
        "",
        f"建议scale_factor:",
        f"  {new_scale:.3f}",
        "",
        f"更新 config.py:",
        f'  "scale_factor": {new_scale:.2f}',
    ]
    for i, line in enumerate(lines):
        color = (0, 255, 0) if "建议" in line else (200, 200, 200)
        cv2.putText(panel, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return np.hstack([overlay, panel])


def main():
    parser = argparse.ArgumentParser(description="Monodepth2 深度标定")
    parser.add_argument("--distance", "-d", type=float, required=True,
                        help="标定目标的真实距离（米），如 2.0")
    parser.add_argument("--capture", "-c", action="store_true",
                        help="从 ESP32 实时拍照")
    parser.add_argument("--image", "-i", type=str,
                        help="使用本地图片路径")
    parser.add_argument("--manual", "-m", action="store_true",
                        help="手动框选墙面区域（默认自动取中心40%）")
    parser.add_argument("--save", "-s", action="store_true",
                        help="保存调试图")
    parser.add_argument("--batch", "-b", type=str,
                        help="批量标定 JSON 文件路径，格式: [{\"image\":\"path\",\"distance\":2.0}, ...]")

    args = parser.parse_args()

    # 初始化深度估计器
    print("=" * 50)
    print("Monodepth2 深度标定")
    print("=" * 50)
    estimator = Monodepth2Estimator(
        scale_factor=DEPTH_CONFIG.get("scale_factor", 5.4),
    )

    if args.batch:
        # 批量标定
        with open(args.batch, "r") as f:
            batch_data = json.load(f)

        scales = []
        for item in batch_data:
            img_path = item["image"]
            dist = item["distance"]
            print(f"\n--- 标定: {img_path} @ {dist}m ---")
            image = load_image(img_path)
            s = calibrate_single(
                image, dist, estimator,
                auto_center=not args.manual,
                save_debug=args.save,
            )
            scales.append(s)

        print("\n" + "=" * 50)
        print("批量标定汇总")
        print("=" * 50)
        for i, (item, s) in enumerate(zip(batch_data, scales)):
            print(f"  {item['image']}: {s:.3f}")
        print(f"\n  平均值: {np.mean(scales):.3f}")
        print(f"  中位数: {np.median(scales):.3f}")
        print(f"  标准差: {np.std(scales):.3f}")
        print(f"\n  ✅ 推荐 scale_factor: {np.median(scales):.2f}")

    else:
        # 单张标定
        if args.capture:
            print(f"\n从 ESP32 拍照 (目标距离: {args.distance}m)...")
            image = capture_from_esp32()
        elif args.image:
            image = load_image(args.image)
        else:
            print("❌ 请指定 --capture 拍照，或 --image 读取本地图片")
            sys.exit(1)

        calibrate_single(
            image, args.distance, estimator,
            auto_center=not args.manual,
            save_debug=args.save,
        )


if __name__ == "__main__":
    main()
