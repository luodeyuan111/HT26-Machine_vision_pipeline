"""
MJPEG 双路视频流接收模块

修复自吴一坤的 drone_viewer.py：
- 命名修正："下视摄像头" → "后视摄像头"
- MJPEG 解析优化：逐字节缓冲，减少粘包丢帧
- 增加 FPS 计算与显示
- 双路画面左右并列显示（非上下堆叠）
- 支持程序化的帧获取接口

技术约束：
- QVGA (320x240) JPEG 推流
- ESP32-S3-CAM x2，一前一后 180°
"""

import io
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import requests


class MJPEGReceiver:
    """
    单路 MJPEG 流接收器
    
    逐字节解析 JPEG 边界（\xff\xd8 ... \xff\xd9），
    比简单的 find 更稳健，能处理粘包和分片。
    """

    JPEG_START = b'\xff\xd8'
    JPEG_END = b'\xff\xd9'

    def __init__(
        self,
        name: str,
        url: str,
        buffer_size: int = 65536,
        timeout: float = 5.0,
        reconnect_interval: float = 2.0,
    ):
        self.name = name
        self.url = url
        self.buffer_size = buffer_size
        self.timeout = timeout
        self.reconnect_interval = reconnect_interval

        # 线程安全的状态
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # FPS 统计
        self._frame_count = 0
        self._fps = 0.0
        self._fps_last_time = time.time()

        # 连接状态
        self._connected = False
        self._last_error: Optional[str] = None

    @property
    def latest_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self) -> None:
        """启动接收线程"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()
        print(f"[Receiver] 启动 {self.name}: {self.url}")

    def stop(self) -> None:
        """停止接收线程"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._connected = False
        print(f"[Receiver] 停止 {self.name}")

    def _receive_loop(self) -> None:
        """主接收循环：持续连接、解析、重连"""
        while self._running:
            try:
                self._connect_and_stream()
            except Exception as e:
                self._last_error = str(e)
                self._connected = False
                if self._running:
                    print(f"[Receiver] {self.name} 连接错误: {e}，{self.reconnect_interval}s 后重连...")
                    time.sleep(self.reconnect_interval)

    def _connect_and_stream(self) -> None:
        """建立连接并持续解析 MJPEG 流"""
        response = requests.get(
            self.url,
            stream=True,
            timeout=self.timeout,
        )
        response.raise_for_status()

        self._connected = True
        print(f"[Receiver] {self.name} 连接成功")

        # 逐字节缓冲解析
        buffer = bytearray()
        frame_start = -1

        for chunk in response.iter_content(chunk_size=4096):
            if not self._running:
                break

            buffer.extend(chunk)

            # 解析循环：尽可能多地提取完整 JPEG 帧
            while True:
                if frame_start == -1:
                    # 查找 JPEG 起始标记
                    frame_start = buffer.find(self.JPEG_START)
                    if frame_start == -1:
                        # 没有起始标记，保留最后 1 字节（可能是不完整的 \xff）
                        buffer = buffer[-1:] if buffer else buffer
                        break

                # 查找 JPEG 结束标记
                frame_end = buffer.find(self.JPEG_END, frame_start + 2)
                if frame_end == -1:
                    # 没有完整帧，保留从 frame_start 开始的数据
                    buffer = buffer[frame_start:]
                    frame_start = 0  # 现在 buffer[0] 就是起始标记
                    break

                # 提取完整 JPEG 帧
                jpeg_data = bytes(buffer[frame_start:frame_end + 2])

                # 解码
                frame = cv2.imdecode(
                    np.frombuffer(jpeg_data, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )

                if frame is not None:
                    self._update_frame(frame)

                # 移除已处理的数据
                buffer = bytearray(buffer[frame_end + 2:])
                frame_start = -1

        self._connected = False

    def _update_frame(self, frame: np.ndarray) -> None:
        """更新最新帧并计算 FPS"""
        with self._frame_lock:
            self._latest_frame = frame
            self._frame_count += 1

        # 每秒更新一次 FPS
        now = time.time()
        elapsed = now - self._fps_last_time
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_last_time = now


class DualCameraReceiver:
    """
    双路摄像头接收管理器
    
    管理前视+后视两路 MJPEG 流，提供统一的帧获取接口。
    """

    def __init__(self, camera_config: Optional[Dict] = None):
        if camera_config is None:
            from ht26_vision.config import CAMERAS
            camera_config = CAMERAS

        self.camera_config = camera_config
        self.receivers: Dict[str, MJPEGReceiver] = {}

        for key, cfg in camera_config.items():
            self.receivers[key] = MJPEGReceiver(
                name=cfg["name"],
                url=cfg["url"],
            )

    def start(self) -> None:
        """启动所有接收器"""
        for receiver in self.receivers.values():
            receiver.start()

    def stop(self) -> None:
        """停止所有接收器"""
        for receiver in self.receivers.values():
            receiver.stop()

    def get_frames(self) -> Dict[str, Optional[np.ndarray]]:
        """获取当前所有摄像头的最新帧"""
        return {name: recv.latest_frame for name, recv in self.receivers.items()}

    def get_status(self) -> Dict[str, Dict]:
        """获取所有接收器状态"""
        return {
            name: {
                "connected": recv.connected,
                "fps": recv.fps,
                "error": recv.last_error,
            }
            for name, recv in self.receivers.items()
        }

    def create_side_by_side_display(self) -> Optional[np.ndarray]:
        """
        创建左右并列的双路画面
        
        Returns:
            拼接后的图像，或 None（如果没有有效帧）
        """
        frames = self.get_frames()
        display_frames = []

        for name, recv in self.receivers.items():
            frame = frames.get(name)
            if frame is not None:
                # 添加名称标签
                labeled = frame.copy()
                cfg = self.camera_config[name]
                cv2.putText(
                    labeled,
                    cfg["name"],
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                # 添加 FPS
                cv2.putText(
                    labeled,
                    f"FPS: {recv.fps:.1f}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    1,
                )
                display_frames.append(labeled)
            else:
                # 黑屏提示
                h = 240
                w = 320
                black = np.zeros((h, w, 3), dtype=np.uint8)
                cfg = self.camera_config[name]
                cv2.putText(
                    black,
                    cfg["name"],
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    black,
                    "Connecting...",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    1,
                )
                display_frames.append(black)

        if not display_frames:
            return None

        # 水平拼接
        return np.hstack(display_frames)

    def run_display_loop(self) -> None:
        """
        运行显示循环（调试用）
        
        按键：
        - Q: 退出
        - S: 截图保存到 data/screenshots/
        """
        import os
        from pathlib import Path

        save_dir = Path(__file__).parent.parent.parent / "data" / "screenshots"
        save_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 60)
        print("双路摄像头监控")
        print("按键: Q=退出, S=截图")
        print("=" * 60)

        self.start()

        try:
            while True:
                display = self.create_side_by_side_display()
                if display is not None:
                    cv2.imshow("HT26 Dual Camera", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    timestamp = time.strftime('%Y%m%d_%H%M%S')
                    for name, frame in self.get_frames().items():
                        if frame is not None:
                            path = save_dir / f"{name}_{timestamp}.jpg"
                            cv2.imwrite(str(path), frame)
                            print(f"截图保存: {path}")
        finally:
            self.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    # 独立测试：运行显示循环
    receiver = DualCameraReceiver()
    receiver.run_display_loop()
