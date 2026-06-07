"""
交互式单目帧捕获模块

硬件现状：只剩一个 ESP32（COM5，原后视）。所有照片都由这一个
物理摄像头拍摄，用户在终端选择"视角"来给照片打标签，实际拍摄时
手动转动无人机来改变朝向。

交互方式：
    W/A/S/D 或 ↑↓←→  → 切换视角（前/左/后/右）
    Enter 或 Space    → 触发帧对捕获（连拍两张 t/t+1，间隔 100ms）
    R                 → 重新拍摄当前视角（覆盖）
    P                 → 结束采集，返回已拍帧对
    Q                 → 直接退出
"""

import select
import sys
import termios
import time
import tty
from typing import Dict, Optional, Tuple

import numpy as np

from ht26_vision.config import ACTIVE_CAMERA
from ht26_vision.receiver.trigger_capture import TriggerCapture


def _clear_screen():
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()


def _write_line(text: str = ""):
    sys.stdout.write(text + "\r\n")
    sys.stdout.flush()


class InteractiveCapture:
    """
    交互式单目帧捕获器

    Usage:
        capture = InteractiveCapture()
        frames_dict = capture.run()
        # frames_dict = {"front": (img_t, img_t1), "back": (img_t, img_t1), ...}
    """

    def __init__(
        self,
        camera_ip: Optional[str] = None,
        camera_port: Optional[int] = None,
        capture_endpoint: str = "/capture",
        pair_interval_ms: float = 100.0,
    ):
        ip = camera_ip or ACTIVE_CAMERA["ip"]
        port = camera_port or ACTIVE_CAMERA.get("port", 80)
        self.capture = TriggerCapture(
            name="primary",
            ip=f"{ip}:{port}",
            capture_endpoint=capture_endpoint,
        )
        self.pair_interval_ms = pair_interval_ms

        self.views = {
            "front": {"label": "前视", "key": "w", "angle_offset": 0},
            "left":  {"label": "左视", "key": "a", "angle_offset": -90},
            "back":  {"label": "后视", "key": "s", "angle_offset": 180},
            "right": {"label": "右视", "key": "d", "angle_offset": 90},
        }
        self.current_view = "front"
        self.frames: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._old_tty = None

    def _enable_raw(self) -> None:
        fd = sys.stdin.fileno()
        self._old_tty = termios.tcgetattr(fd)
        tty.setraw(fd)

    def _disable_raw(self) -> None:
        if self._old_tty is not None:
            fd = sys.stdin.fileno()
            termios.tcsetattr(fd, termios.TCSADRAIN, self._old_tty)
            self._old_tty = None

    def _read_key(self, timeout: float = 0.05) -> Optional[str]:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if ready:
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                seq = sys.stdin.read(2) if select.select([sys.stdin], [], [], 0.05)[0] else ""
                if seq == "[A":
                    return "UP"
                elif seq == "[B":
                    return "DOWN"
                elif seq == "[C":
                    return "RIGHT"
                elif seq == "[D":
                    return "LEFT"
                return None
            return ch
        return None

    def _draw(self) -> None:
        _clear_screen()
        _write_line("=" * 52)
        _write_line("  HT26 交互式单目采集")
        _write_line("=" * 52)
        _write_line()
        _write_line("  可用视角（W/A/S/D 切换，↑↓←→ 也可）：")
        _write_line()

        for key, info in self.views.items():
            marker = ">>>" if key == self.current_view else "   "
            if key in self.frames:
                status = "✅ 已拍"
                t, t1 = self.frames[key]
                detail = f"  ({t.shape[1]}x{t.shape[0]})"
            else:
                status = "❌ 未拍"
                detail = ""
            _write_line(
                f"  {marker} [{info['key'].upper()}] {info['label']:4s}  {status}{detail}"
            )

        _write_line()
        _write_line("-" * 52)
        _write_line("  [Enter]  拍摄帧对 (t + t+1, 间隔 100ms)")
        _write_line("  [R]      重新拍摄当前视角")
        _write_line("  [P]      结束采集，开始处理")
        _write_line("  [Q]      退出")
        _write_line("-" * 52)
        _write_line(
            f"  当前: {self.views[self.current_view]['label']} "
            f"| 已准备: {list(self.frames.keys())}"
        )
        _write_line()

    def _capture_pair(self) -> bool:
        view = self.current_view
        label = self.views[view]["label"]
        _write_line()
        _write_line(f"  [{label}] 正在连接 {self.capture.capture_url} ...")

        frame_t, frame_t1 = self.capture.capture_pair(interval_ms=self.pair_interval_ms)

        if frame_t is None or frame_t1 is None:
            _write_line(f"  [{label}] ❌ 失败: {self.capture.last_error}")
            return False

        self.frames[view] = (frame_t, frame_t1)
        _write_line(
            f"  [{label}] ✅ 成功 | "
            f"t={frame_t.shape[1]}x{frame_t.shape[0]}, "
            f"t+1={frame_t1.shape[1]}x{frame_t1.shape[0]}"
        )
        return True

    def _check_connection(self) -> bool:
        """预检网络连接"""
        _write_line("  正在检测 ESP32 连接...")
        try:
            frame = self.capture.capture_single()
            if frame is not None:
                _write_line(f"  ✅ ESP32 在线，图像: {frame.shape[1]}x{frame.shape[0]}")
                return True
            else:
                _write_line(f"  ❌ 连接失败: {self.capture.last_error}")
                return False
        except Exception as e:
            _write_line(f"  ❌ 检测异常: {e}")
            return False

    def run(self) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        # 启动前预检
        _clear_screen()
        _write_line("=" * 52)
        _write_line("  HT26 交互式单目采集")
        _write_line("=" * 52)
        _write_line()
        if not self._check_connection():
            _write_line()
            _write_line("  请检查:")
            _write_line("  1. 手机和电脑是否连同一个热点")
            _write_line("  2. ESP32 是否显示 'WiFi 连接成功'")
            _write_line("  3. IP 配置是否正确 (config.py)")
            _write_line("  4. 运行: python scripts/check_esp32.py")
            _write_line()
            _write_line("  按 Enter 继续尝试 / 按 Q 退出")
            key = None
            while key not in ("\r", "\n", "q", "Q"):
                key = self._read_key(timeout=0.5)
            if key in ("q", "Q"):
                return None

        try:
            self._enable_raw()
            while True:
                self._draw()
                key = self._read_key(timeout=0.1)
                if key is None:
                    continue

                if key == "\x03":
                    raise KeyboardInterrupt

                if key.lower() == "q":
                    return None

                if key.lower() == "p":
                    return dict(self.frames)

                if key.lower() == "w" or key == "UP":
                    self.current_view = "front"
                elif key.lower() == "s" or key == "DOWN":
                    self.current_view = "back"
                elif key.lower() == "a" or key == "LEFT":
                    self.current_view = "left"
                elif key.lower() == "d" or key == "RIGHT":
                    self.current_view = "right"

                elif key.lower() == "r":
                    if self.current_view in self.frames:
                        del self.frames[self.current_view]
                        _write_line(f"  已清除 [{self.views[self.current_view]['label']}]，准备重拍...")
                        time.sleep(0.3)

                elif key == "\r" or key == "\n" or key == " ":
                    self._draw()
                    self._capture_pair()
                    time.sleep(0.5)

        except KeyboardInterrupt:
            return None
        finally:
            self._disable_raw()
            _clear_screen()


if __name__ == "__main__":
    capture = InteractiveCapture()
    result = capture.run()
    if result:
        print("\n采集完成，已拍视角:")
        for view, (t, t1) in result.items():
            print(f"  {view}: {t.shape[1]}x{t.shape[0]} x2")
    else:
        print("\n已取消")
