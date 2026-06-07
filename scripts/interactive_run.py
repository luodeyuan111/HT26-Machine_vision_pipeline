"""
HT26 交互式单目采集 + 机器视觉处理

用法：
    cd /media/velya/SU700-Linux/code/HT26
    source .venv/bin/activate
    python scripts/interactive_run.py

流程：
    1. 终端交互式采集（W/A/S/D 选视角，Enter 拍帧对，P 结束）
    2. 自动运行机器视觉 Pipeline
    3. 保存结果到 data/output/interactive_*/

注意：
    - 每次 Enter 会连拍两张图（t 和 t+1，间隔 100ms），满足光流需要
    - 拍完后手动转动无人机，再选下一个视角
    - 可以只拍一个视角，也可以拍多个
"""

import shutil
import sys
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ht26_vision.pipeline import VisionPipeline
from ht26_vision.receiver import InteractiveCapture

OUTPUT_BASE = PROJECT_ROOT / "data" / "output"

# --------------------------------------------------------------------------- #
# 可视化工具（从 test_with_images.py 复用）
# --------------------------------------------------------------------------- #

def save(name: str, img: np.ndarray, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{name}.jpg"), img)


def save_depth(name: str, depth: np.ndarray, output_dir: Path):
    d_min, d_max = depth.min(), depth.max()
    if d_max > d_min:
        norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(depth, dtype=np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    denoised = cv2.medianBlur(norm, 5)
    color_denoised = cv2.applyColorMap(denoised, cv2.COLORMAP_JET)
    save(f"{name}_depth_gray", norm, output_dir)
    save(f"{name}_depth_color", color, output_dir)
    save(f"{name}_depth_denoised", color_denoised, output_dir)
    print(f"   深度图 {name}: {d_min:.2f}m~{d_max:.2f}m")


def save_flow(name: str, flow: np.ndarray, output_dir: Path):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    save(f"{name}_flow", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), output_dir)


def draw_obstacle_polar(obs, title: str = "") -> np.ndarray:
    viz = np.zeros((440, 400, 3), dtype=np.uint8)
    cx, cy = 200, 220
    max_d = 15.0
    scale = 170 / max_d

    for r_m in [2, 5, 10, 15]:
        r_px = int(r_m * scale)
        cv2.circle(viz, (cx, cy), r_px, (50, 50, 50), 1)
        cv2.putText(viz, f"{r_m}m", (cx + 6, cy - r_px + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    labels = [(0, "Front"), (90, "Left"), (180, "Back"), (270, "Right")]
    for deg, label in labels:
        rad = np.radians(deg)
        x2 = int(cx + 195 * np.sin(rad))
        y2 = int(cy - 195 * np.cos(rad))
        cv2.line(viz, (cx, cy), (x2, y2), (35, 35, 35), 1)
        tx = int(cx + 205 * np.sin(rad))
        ty = int(cy - 205 * np.cos(rad))
        cv2.putText(viz, label, (tx - 20, ty + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    if obs and obs.depths is not None and obs.angles is not None:
        for i in range(len(obs.depths)):
            d = obs.depths[i]
            if d >= max_d or d <= 0.1:
                continue
            angle = obs.angles[i]
            r_px = int(d * scale)
            x = int(cx - r_px * np.sin(angle))
            y = int(cy - r_px * np.cos(angle))
            safe = obs.safety_mask[i] if obs.safety_mask is not None else True
            color = (0, 255, 0) if safe else (0, 0, 255)
            cv2.circle(viz, (x, y), 4 if safe else 6, color, -1)

    cv2.circle(viz, (cx, cy), 7, (255, 255, 255), -1)
    cv2.circle(viz, (cx, cy), 7, (0, 165, 255), 2)

    if title:
        safe_title = title.replace("°", "deg")
        cv2.putText(viz, safe_title, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    return viz


def save_ply(name: str, points: np.ndarray, colors: np.ndarray, output_dir: Path):
    path = output_dir / f"{name}.ply"
    n = points.shape[0]
    has_color = colors is not None and colors.shape[0] == n
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            if has_color:
                f.write(f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f} "
                        f"{int(colors[i,0])} {int(colors[i,1])} {int(colors[i,2])}\n")
            else:
                f.write(f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f}\n")
    print(f"   点云 {name}.ply: {n} 点")


def normalize_angle_deg(angle: float) -> float:
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("HT26 交互式单目采集 + 机器视觉处理")
    print("=" * 60)

    # -------- 阶段1: 交互式采集 --------
    print("\n>>> 阶段1: 交互式采集")
    print("    按 W/A/S/D 选视角，Enter 拍摄帧对，P 结束\n")

    capture = InteractiveCapture()
    frames_dict = capture.run()

    if frames_dict is None:
        print("\n已取消，退出。")
        return

    if not frames_dict:
        print("\n未拍摄任何帧对，退出。")
        return

    print("\n采集完成:")
    for view, (t, t1) in frames_dict.items():
        print(f"  {view}: {t.shape[1]}x{t.shape[0]} x2")

    # -------- 阶段2: 运行 Pipeline --------
    print("\n" + "=" * 60)
    print(">>> 阶段2: 机器视觉处理")
    print("=" * 60)

    pipeline = VisionPipeline()
    t0 = time.time()
    result = pipeline.process_camera_dict(frames_dict)
    print(f"\n处理耗时: {time.time()-t0:.1f}s")

    # -------- 阶段3: 保存结果 --------
    print("\n" + "=" * 60)
    print(">>> 阶段3: 保存结果")
    print("=" * 60)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_BASE / f"interactive_{timestamp_str}"
    if OUTPUT_BASE.exists():
        # 只清理旧的 interactive_ 目录，保留其他
        for old_dir in OUTPUT_BASE.glob("interactive_*"):
            shutil.rmtree(old_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存原始输入图
    for view, (t, t1) in frames_dict.items():
        save(f"input_{view}_t", t, output_dir)
        save(f"input_{view}_t1", t1, output_dir)

    # 保存各视角的神经网络中间结果（如果 pipeline 里能取到）
    # 注意：pipeline 内部已经处理了，但中间图不直接暴露。
    # 如需深度/光流图，可单独跑 NeuralPerception；这里先输出最终视觉结果。

    warnings = result.warnings or []
    if warnings:
        print(f"\n⚠️ 警告: {warnings}")

    # 各视角障碍物
    for view in frames_dict.keys():
        state = getattr(result, f"{view}_state", None) or (
            result.front_state if view == "front" else
            result.back_state if view == "back" else None
        )
        if state and state.obstacle_frame:
            viz = draw_obstacle_polar(state.obstacle_frame, title=f"{view.upper()} FOV")
            save(f"obstacle_{view}", viz, output_dir)
            obs = state.obstacle_frame
            ca = normalize_angle_deg(obs.closest_angle)
            print(f"\n📷 {view}: 最近={obs.closest_depth:.2f}m @ {ca:.1f}° 覆盖={obs.coverage_ratio:.1%}")

    # 融合结果
    if result.fused_obstacle:
        obs = result.fused_obstacle
        ca = normalize_angle_deg(obs.closest_angle)
        print(f"\n🚧 融合: 最近={obs.closest_depth:.2f}m @ {ca:.1f}° 覆盖={obs.coverage_ratio:.1%} 聚类={obs.n_clusters}")
        save("obstacle_fused", draw_obstacle_polar(obs, title="FUSED 360deg"), output_dir)

    if result.ego_motion:
        m = result.ego_motion
        print(f"\n🔄 运动: t=[{m.translation[0]:.2f}, {m.translation[1]:.2f}, {m.translation[2]:.2f}]m conf={m.confidence:.2f}")

    # 点云
    if result.fused_point_cloud and result.fused_point_cloud.n_points > 0:
        pc = result.fused_point_cloud
        print(f"\n☁️  融合点云: {pc.n_points} 点")
        colors = np.full((pc.n_points, 3), 200, dtype=np.uint8) if pc.colors is None else pc.colors
        save_ply("pointcloud_fused", pc.points, colors, output_dir)
    else:
        print("\n☁️  融合点云: 无")

    for view in frames_dict.keys():
        state = getattr(result, f"{view}_state", None) or (
            result.front_state if view == "front" else
            result.back_state if view == "back" else None
        )
        if state and state.point_cloud and state.point_cloud.n_points > 0:
            pc = state.point_cloud
            colors = np.full((pc.n_points, 3), 200, dtype=np.uint8) if pc.colors is None else pc.colors
            save_ply(f"pointcloud_{view}", pc.points, colors, output_dir)
            print(f"   {view} 点云: {pc.n_points} 点")

    pipeline.release()
    print(f"\n✅ 完成，结果保存在: {output_dir}")
    print("\n📁 输出文件:")
    for f in sorted(output_dir.glob("*")):
        print(f"   {f.name:50s} {f.stat().st_size:>10,} B")


if __name__ == "__main__":
    main()
