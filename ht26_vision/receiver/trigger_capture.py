"""
触发式帧捕获模块

替代持续 MJPEG 视频流，按需 HTTP 请求获取单张 JPEG。

设计：
- 每个摄像头有一个 capture URL（可配置，默认 /capture）
- 支持：单帧捕获、连续双帧捕获（用于光流）
- 一次完整处理需要 4 张图：前视(t, t+1) + 后视(t, t+1)

HTTP 摄像头端点示例：
    GET http://192.168.1.100/capture  → 返回单张 JPEG

如果摄像头支持一次返回两帧：
    GET http://192.168.1.100/capture?frames=2  → 返回两张 JPEG
"""

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests


class TriggerCapture:
    """
    单摄像头触发式帧捕获器
    """

    def __init__(
        self,
        name: str,
        ip: str,
        capture_endpoint: str = "/capture",
        timeout: float = 5.0,
    ):
        self.name = name
        self.ip = ip
        self.capture_url = f"http://{ip}{capture_endpoint}"
        self.timeout = timeout

        self._last_error: Optional[str] = None

    def capture_single(self) -> Optional[np.ndarray]:
        """
        捕获单帧
        
        Returns:
            BGR 图像数组，或 None（失败）
        """
        try:
            response = requests.get(
                self.capture_url,
                timeout=self.timeout,
            )
            response.raise_for_status()

            # 检查 Content-Type
            content_type = response.headers.get("Content-Type", "")

            if "image/jpeg" in content_type or response.content[:2] == b"\xff\xd8":
                # 单张 JPEG
                frame = cv2.imdecode(
                    np.frombuffer(response.content, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if frame is not None:
                    self._last_error = None
                    return frame
                else:
                    self._last_error = "JPEG 解码失败"
            else:
                self._last_error = f"未知响应类型: {content_type}"

        except requests.exceptions.ConnectionError as e:
            self._last_error = f"连接失败: {e}"
        except requests.exceptions.Timeout:
            self._last_error = "请求超时"
        except Exception as e:
            self._last_error = str(e)

        return None

    def capture_pair(
        self,
        interval_ms: float = 100.0,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        连续捕获两帧（用于光流）
        
        Args:
            interval_ms: 两帧之间的时间间隔（毫秒），默认 100ms
        
        Returns:
            (frame_t, frame_t1)
        """
        frame_t = self.capture_single()
        if frame_t is None:
            return None, None

        if interval_ms > 0:
            time.sleep(interval_ms / 1000.0)

        frame_t1 = self.capture_single()
        return frame_t, frame_t1

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error


class DualCameraTriggerCapture:
    """
    双摄像头触发式捕获管理器
    
    管理前视+后视两个摄像头的帧捕获。
    """

    def __init__(self, camera_config: Optional[Dict] = None):
        if camera_config is None:
            from ht26_vision.config import CAMERAS
            camera_config = CAMERAS

        self.camera_config = camera_config
        self.captures: Dict[str, TriggerCapture] = {}

        for key, cfg in camera_config.items():
            self.captures[key] = TriggerCapture(
                name=cfg["name"],
                ip=cfg["ip"],
            )

    def capture_all_single(self) -> Dict[str, Optional[np.ndarray]]:
        """
        同时捕获所有摄像头的单帧
        
        Returns:
            {"front": frame, "back": frame}
        """
        return {name: cap.capture_single() for name, cap in self.captures.items()}

    def capture_all_pairs(
        self,
        interval_ms: float = 100.0,
    ) -> Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        顺序捕获所有摄像头的帧对
        
        捕获顺序：
        1. 前视 frame_t
        2. 前视 frame_t1 (间隔 interval_ms)
        3. 后视 frame_t
        4. 后视 frame_t1 (间隔 interval_ms)
        
        这样前视和后视的 frame_t 时间接近，frame_t1 时间也接近。
        
        Returns:
            {
                "front": (frame_t, frame_t1),
                "back": (frame_t, frame_t1),
            }
        """
        results = {}
        for name, cap in self.captures.items():
            print(f"[Capture] 捕获 {name} 帧对...")
            frame_t, frame_t1 = cap.capture_pair(interval_ms=interval_ms)
            results[name] = (frame_t, frame_t1)

            if frame_t is None or frame_t1 is None:
                print(f"[Capture] ⚠️ {name} 捕获失败: {cap.last_error}")

        return results

    def get_status(self) -> Dict[str, Dict]:
        """获取所有摄像头状态"""
        return {
            name: {
                "url": cap.capture_url,
                "last_error": cap.last_error,
            }
            for name, cap in self.captures.items()
        }

    def display_frames(
        self,
        frames: Dict[str, Optional[np.ndarray]],
        window_name: str = "HT26 Capture",
    ) -> None:
        """显示捕获的帧（调试用）"""
        display_frames = []
        for name in ["front", "back"]:
            frame = frames.get(name)
            if frame is not None:
                labeled = frame.copy()
                cfg = self.camera_config[name]
                cv2.putText(
                    labeled, cfg["name"], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                display_frames.append(labeled)
            else:
                black = np.zeros((240, 320, 3), dtype=np.uint8)
                cfg = self.camera_config[name]
                cv2.putText(
                    black, cfg["name"], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )
                cv2.putText(
                    black, "Failed", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1,
                )
                display_frames.append(black)

        if display_frames:
            display = np.hstack(display_frames)
            cv2.imshow(window_name, display)
            cv2.waitKey(1)


if __name__ == "__main__":
    # 独立测试
    capture = DualCameraTriggerCapture()
    print("状态:", capture.get_status())

    print("\n测试单帧捕获...")
    frames = capture.capture_all_single()
    for name, frame in frames.items():
        if frame is not None:
            print(f"  {name}: {frame.shape}")
        else:
            print(f"  {name}: 失败")

    print("\n测试帧对捕获（间隔 100ms）...")
    pairs = capture.capture_all_pairs(interval_ms=100)
    for name, (t, t1) in pairs.items():
        if t is not None and t1 is not None:
            print(f"  {name}: t={t.shape}, t1={t1.shape}")
        else:
            print(f"  {name}: 失败")
