"""摄像头接收模块"""

from .mjpeg_receiver import MJPEGReceiver, DualCameraReceiver
from .trigger_capture import TriggerCapture, DualCameraTriggerCapture
from .interactive_capture import InteractiveCapture

__all__ = [
    "MJPEGReceiver",
    "DualCameraReceiver",
    "TriggerCapture",
    "DualCameraTriggerCapture",
    "InteractiveCapture",
]
