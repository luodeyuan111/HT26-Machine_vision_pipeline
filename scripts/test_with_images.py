"""
用手机拍的真实照片测试完整 pipeline

用法：
1. 把手机横过来，拍 4 张照片放到 data/test_images/：
   front_t.jpg, front_t1.jpg, back_t.jpg, back_t1.jpg
2. 运行: python scripts/test_with_images.py

输出：深度图、光流图、极坐标障碍物图、点云PLY+多视角截图+Plotly交互HTML

深度图颜色说明(Jet伪彩色):
   🔴 红色/黄色 = 近 (0~5m)
   🟢 绿色 = 中等 (5~10m)
   🔵 蓝色 = 远 (>10m)
"""

import sys
import shutil
from pathlib import Path
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ht26_vision.pipeline import VisionPipeline
from ht26_vision.neural import NeuralPerception

INPUT_DIR = PROJECT_ROOT / "data" / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
TARGET_SIZE = (320, 240)


def load_image(path: Path) -> np.ndarray:
    if not path.exists():
        return None
    img = cv2.imread(str(path))
    if img is None:
        print(f"⚠️ 无法读取: {path}")
    return img


def resize_to_qvga(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    tw, th = TARGET_SIZE
    scale = max(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    sx, sy = (nw - tw) // 2, (nh - th) // 2
    return resized[sy:sy + th, sx:sx + tw]


def generate_placeholder(name: str) -> np.ndarray:
    w, h = TARGET_SIZE
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        img[y, :] = int(80 + y * 0.3)
    objects = [
        (50, 80, 120, 160, (120, 80, 60)),
        (180, 60, 260, 140, (60, 100, 80)),
        (100, 20, 220, 50, (150, 150, 160)),
    ]
    for x1, y1, x2, y2, color in objects:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), tuple(min(255, c + 30) for c in color), 2)
    noise = np.random.randint(-10, 10, (h, w, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def save(name: str, img: np.ndarray):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_DIR / f"{name}.jpg"), img)


def save_depth(name: str, depth: np.ndarray):
    """保存深度图：原始灰度 + Jet伪彩色 + 中值滤波去噪版"""
    d_min, d_max = depth.min(), depth.max()
    if d_max > d_min:
        norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(depth, dtype=np.uint8)

    color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    denoised = cv2.medianBlur(norm, 5)
    color_denoised = cv2.applyColorMap(denoised, cv2.COLORMAP_JET)

    save(f"{name}_depth_gray", norm)
    save(f"{name}_depth_color", color)
    save(f"{name}_depth_denoised", color_denoised)
    print(f"   深度图 {name}: {d_min:.2f}m~{d_max:.2f}m (红=近,蓝=远)")


def save_flow(name: str, flow: np.ndarray):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    save(f"{name}_flow", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def save_flow_quiver(name: str, flow: np.ndarray, background: np.ndarray = None, step: int = 12):
    """用箭头（quiver）形式可视化光流，叠加在背景图上"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    H, W = flow.shape[:2]
    y, x = np.mgrid[0:H:step, 0:W:step]
    u = flow[y, x, 0]
    v = flow[y, x, 1]

    # 限制箭头最大显示长度，避免重叠
    mag = np.sqrt(u**2 + v**2)
    max_len = step * 0.7
    too_long = mag > max_len
    u = np.where(too_long, u / mag * max_len, u)
    v = np.where(too_long, v / mag * max_len, v)

    # 按角度着色
    ang = np.arctan2(v, u)
    colors = plt.cm.hsv((ang + np.pi) / (2 * np.pi))

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    if background is not None:
        bg_rgb = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
        ax.imshow(bg_rgb)

    ax.quiver(
        x, y, u, v,
        color=colors.reshape(-1, 4),
        angles='xy', scale_units='xy', scale=1,
        width=0.004, headwidth=3, headlength=4,
    )
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')
    fig.tight_layout(pad=0)

    out_path = OUTPUT_DIR / f"{name}_flow_quiver.jpg"
    fig.savefig(str(out_path), bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"   光流箭头图: {out_path.name}")


def save_segmentation(name: str, image: np.ndarray, points: np.ndarray, labels: np.ndarray, segment_info: dict):
    """可视化语义分割结果：在原图上标注特征点簇标签"""
    from ht26_vision.neural.segmentation import TraditionalSegmenter

    canvas = image.copy()
    h, w = canvas.shape[:2]

    # 识别背景标签
    segmenter = TraditionalSegmenter()
    bg_label = segmenter.identify_background(labels, segment_info)

    # 颜色映射（背景=绿，其他簇按序分配）
    palette = {
        bg_label: (0, 255, 0),      # 背景 = 绿（用于运动估计）
    }
    other_colors = [(0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    idx = 0
    for lbl in np.unique(labels):
        if lbl not in palette:
            palette[lbl] = other_colors[idx % len(other_colors)]
            idx += 1

    # 画点
    for pt, lbl in zip(points, labels):
        x, y = int(pt[0]), int(pt[1])
        color = palette.get(lbl, (128, 128, 128))
        cv2.circle(canvas, (x, y), 3, color, -1)
        cv2.circle(canvas, (x, y), 3, (255, 255, 255), 1)

    # 图例
    legend_items = [(bg_label, "background (ego-motion)")]
    for lbl in sorted(palette.keys()):
        if lbl != bg_label:
            legend_items.append((lbl, f"cluster {lbl}"))

    y_offset = 20
    for lbl, text in legend_items:
        color = palette[lbl]
        cv2.circle(canvas, (10, y_offset), 5, color, -1)
        cv2.putText(canvas, text, (22, y_offset + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y_offset += 16

    # 统计文字
    info_text = f"n_points={len(points)} n_clusters={len(np.unique(labels))}"
    cv2.putText(canvas, info_text, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    save(f"{name}_segmentation", canvas)
    print(f"   语义分割图: {name}_segmentation.jpg")


def save_ply(name: str, points: np.ndarray, colors: np.ndarray = None):
    path = OUTPUT_DIR / f"{name}.ply"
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


def draw_obstacle_polar(obs, title: str = "") -> np.ndarray:
    """极坐标障碍物图（俯视）：Front=上, Left=左, Back=下, Right=右"""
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


def render_pointcloud_o3d(points: np.ndarray, name: str, width: int = 800, height: int = 600):
    """用Open3D渲染点云：多视角截图 + 带坐标轴"""
    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 按高度(Y轴)着色
        y = points[:, 1]
        y_min, y_max = y.min(), y.max()
        if y_max > y_min:
            colors = np.zeros((len(points), 3))
            norm = (y - y_min) / (y_max - y_min)
            colors[:, 0] = norm
            colors[:, 1] = 1.0 - norm
            colors[:, 2] = 0.5
            pcd.colors = o3d.utility.Vector3dVector(colors)

        # 坐标轴 (1米长)
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=name, width=width, height=height, visible=False)
        vis.add_geometry(pcd)
        vis.add_geometry(axis)

        # 渲染选项：白背景，点大小
        opt = vis.get_render_option()
        opt.background_color = np.asarray([1.0, 1.0, 1.0])
        opt.point_size = 2.0

        ctr = vis.get_view_control()

        views = {
            "iso":    {"front": [1, 1, -1], "up": [0, 1, 0]},      # 等轴测
            "top":    {"front": [0, 1, 0], "up": [0, 0, -1]},      # 俯视
            "front":  {"front": [0, 0, -1], "up": [0, 1, 0]},     # 正视
            "side":   {"front": [-1, 0, 0], "up": [0, 1, 0]},     # 侧视
        }

        for view_name, cfg in views.items():
            ctr.set_front(cfg["front"])
            ctr.set_lookat([0, 0, 0])
            ctr.set_up(cfg["up"])
            ctr.set_zoom(0.5)

            vis.poll_events()
            vis.update_renderer()
            img = vis.capture_screen_float_buffer(False)
            img_np = (np.asarray(img) * 255).astype(np.uint8)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            save(f"{name}_{view_name}", img_np)
            print(f"   Open3D {view_name}: {name}_{view_name}.jpg")

        vis.destroy_window()
    except Exception as e:
        print(f"   Open3D渲染跳过: {e}")


def render_plotly_html(points: np.ndarray, name: str):
    """生成Plotly交互式HTML（浏览器可旋转）"""
    try:
        import plotly.graph_objects as go

        # 采样显示，避免HTML过大
        n = len(points)
        step = max(1, n // 5000)
        pts = points[::step]

        fig = go.Figure(data=[go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 2],  # Plotly默认Z向上，我们把Z作为高度
            z=pts[:, 1],  # Y作为深度
            mode='markers',
            marker=dict(
                size=1.5,
                color=pts[:, 1],
                colorscale='Viridis',
                opacity=0.8,
            ),
            name='Point Cloud'
        )])

        # 坐标轴
        axis_cfg = dict(range=[-10, 10], backgroundcolor="rgb(230,230,230)", showgrid=True)
        fig.update_layout(
            title=f"{name} 交互式点云 (可拖拽旋转)",
            scene=dict(
                xaxis_title="X (右)",
                yaxis_title="Z (前)",
                zaxis_title="Y (上)",
                xaxis=axis_cfg,
                yaxis=axis_cfg,
                zaxis=axis_cfg,
                aspectmode='cube',
            ),
            width=900,
            height=700,
            margin=dict(l=0, r=0, b=0, t=30),
        )

        html_path = OUTPUT_DIR / f"{name}.html"
        fig.write_html(str(html_path))
        print(f"   Plotly交互图: {html_path} ({len(pts)} 点显示)")
    except Exception as e:
        print(f"   Plotly生成跳过: {e}")


def normalize_angle_deg(angle: float) -> float:
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def save_timing_report(timing_data: dict, overall_ms: float):
    """生成 Markdown 耗时报告并保存"""
    lines = [
        "# HT26 Pipeline 耗时报告",
        "",
        f"- 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 整体总耗时: **{overall_ms:.1f} ms** ({overall_ms/1000:.2f} s)",
        "",
        "## 模块耗时明细",
        "",
        "| 模块 | front (ms) | back (ms) | total (ms) |",
        "|------|-----------:|----------:|-----------:|",
    ]

    rows = [
        ("光流估计", "flow", "neural_flow_time"),
        ("深度估计", "depth", "neural_depth_time"),
        ("分割", "segmentation", "neural_seg_time"),
        ("障碍物提取", "obstacle", None),
        ("点云构建", "point_cloud", None),
        ("运动估计", "motion_estimation", None),
    ]

    for label, key, neural_key in rows:
        vals = []
        lookup_key = neural_key if neural_key else key
        for cam in ["front", "back"]:
            cam_data = timing_data.get(cam, {})
            v = cam_data.get(lookup_key, 0.0)
            vals.append(f"{v:.1f}")
        total = timing_data.get("front", {}).get(lookup_key, 0.0) + timing_data.get("back", {}).get(lookup_key, 0.0)
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {total:.1f} |")

    # 神经网络总计（per camera）
    for label, key in [("神经网络总计", "neural_perception")]:
        vals = []
        for cam in ["front", "back"]:
            v = timing_data.get(cam, {}).get(key, 0.0)
            vals.append(f"{v:.1f}")
        total = timing_data.get("front", {}).get(key, 0.0) + timing_data.get("back", {}).get(key, 0.0)
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {total:.1f} |")

    # 双摄像头融合（整体）
    fusion_ms = timing_data.get("fusion", 0.0)
    lines.append(f"| 双摄像头融合 | - | - | {fusion_ms:.1f} |")

    lines.append("")
    lines.append("## 说明")
    lines.append("")
    lines.append("- 各模块耗时为并行累加关系（front / back 串行或并行执行，此处按实际顺序累加）")
    lines.append("- `神经网络总计` 包含光流估计 + 深度估计 + 分割 + 组装输出的总时间")
    lines.append("- `整体总耗时` 为从输入到最终融合结果的端到端时间")
    lines.append("")

    md_path = OUTPUT_DIR / "timing_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n📝 耗时报告: {md_path}")


def main():
    print("=" * 60)
    print("HT26 真实照片测试")
    print("=" * 60)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        print("🗑️  已清空 data/output/")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    names = ["front_t", "front_t1", "back_t", "back_t1"]
    frames = {}
    for name in names:
        img = load_image(INPUT_DIR / f"{name}.jpg")
        if img is not None:
            oh, ow = img.shape[:2]
            img = resize_to_qvga(img)
            print(f"✅ {name}: {ow}x{oh} -> {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
        else:
            img = generate_placeholder(name)
            print(f"⚠️ {name}: 未找到照片，使用占位图")
        frames[name] = img
        save(f"input_{name}", img)

    # ========== 神经网络推理 ==========
    print("\n" + "=" * 60)
    print("神经网络推理（深度 + 光流）")
    print("=" * 60)

    perception = NeuralPerception()
    neural_outputs = {}

    for cam_name, t_name, t1_name in [("front", "front_t", "front_t1"),
                                       ("back", "back_t", "back_t1")]:
        print(f"\n[{cam_name}] 处理中...")
        t0 = time.time()
        out = perception.process_pair(frames[t_name], frames[t1_name])
        print(f"   耗时: {time.time()-t0:.2f}s, 特征点: {out.feature_points.get('n_features', 0)}")
        neural_outputs[cam_name] = out

        if "depth_t" in out.depth_maps:
            save_depth(f"{cam_name}_t", out.depth_maps["depth_t"])
        if "depth_t1" in out.depth_maps:
            save_depth(f"{cam_name}_t1", out.depth_maps["depth_t1"])
        if "flow_field" in out.optical_flow:
            save_flow(cam_name, out.optical_flow["flow_field"])
            save_flow_quiver(cam_name, out.optical_flow["flow_field"], frames[t_name])

        # 语义分割可视化
        pts = out.feature_points.get("points_t")
        lbls = out.segmentation.get("labels")
        seg_info = out.segmentation.get("segments", {})
        if pts is not None and lbls is not None and len(pts) == len(lbls):
            save_segmentation(cam_name, frames[t_name], pts, lbls, seg_info)

    # ========== 完整 Pipeline ==========
    print("\n" + "=" * 60)
    print("完整 Pipeline（融合）")
    print("=" * 60)

    pipeline = VisionPipeline()
    t_overall_start = time.time()
    result = pipeline.process_four_frames(
        frames["front_t"], frames["front_t1"],
        frames["back_t"], frames["back_t1"],
    )
    overall_ms = (time.time() - t_overall_start) * 1000.0
    print(f"\n总耗时: {overall_ms/1000:.1f}s")

    # ========== 结果输出 ==========
    print("\n" + "=" * 60)
    print("结果")
    print("=" * 60)

    if result.warnings:
        print(f"⚠️ 警告: {result.warnings}")

    for cam_name in ["front", "back"]:
        state = getattr(result, f"{cam_name}_state", None)
        if state and state.obstacle_frame:
            viz = draw_obstacle_polar(state.obstacle_frame, title=f"{cam_name.upper()} 90deg FOV")
            save(f"obstacle_{cam_name}", viz)
            obs = state.obstacle_frame
            ca = normalize_angle_deg(obs.closest_angle)
            print(f"\n📷 {cam_name}: 最近={obs.closest_depth:.2f}m @ {ca:.1f}° 覆盖={obs.coverage_ratio:.1%}")

    if result.fused_obstacle:
        obs = result.fused_obstacle
        ca = normalize_angle_deg(obs.closest_angle)
        print(f"\n🚧 融合360deg: 最近={obs.closest_depth:.2f}m @ {ca:.1f}° 覆盖={obs.coverage_ratio:.1%} 聚类={obs.n_clusters}")
        save("obstacle_fused", draw_obstacle_polar(obs, title="FUSED 360deg"))

    if result.ego_motion:
        m = result.ego_motion
        print(f"\n🔄 运动: t=[{m.translation[0]:.2f}, {m.translation[1]:.2f}, {m.translation[2]:.2f}]m conf={m.confidence:.2f}")

    if result.fused_point_cloud and result.fused_point_cloud.n_points > 0:
        pc = result.fused_point_cloud
        print(f"\n☁️  融合点云: {pc.n_points} 点")
        save_ply("pointcloud_fused", pc.points)
        render_pointcloud_o3d(pc.points, "pointcloud_fused")
        render_plotly_html(pc.points, "pointcloud_fused")

    for cam in ["front", "back"]:
        st = getattr(result, f"{cam}_state", None)
        if st and st.point_cloud and st.point_cloud.n_points > 0:
            save_ply(f"pointcloud_{cam}", st.point_cloud.points)
            render_pointcloud_o3d(st.point_cloud.points, f"pointcloud_{cam}")
            render_plotly_html(st.point_cloud.points, f"pointcloud_{cam}")

    pipeline.release()

    # ========== 耗时报告 ==========
    timing_data: dict = {}
    for cam in ["front", "back"]:
        st = getattr(result, f"{cam}_state", None)
        if st and st.debug:
            timing_data[cam] = dict(st.debug)

    timing_data["fusion"] = result.quality.get("fusion_time_ms", 0.0)

    save_timing_report(timing_data, overall_ms)

    print(f"\n✅ 完成，结果在: {OUTPUT_DIR}")
    print("\n📁 输出文件:")
    for f in sorted(OUTPUT_DIR.glob("*")):
        print(f"   {f.name:50s} {f.stat().st_size:>10,} B")


if __name__ == "__main__":
    main()
