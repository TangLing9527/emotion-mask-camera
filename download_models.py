"""
download_models.py
==================
下载全部模型文件到 models/ 目录（已存在且大小正常则跳过）。

国内直连 GitHub 经常抽风，脚本里准备了镜像地址，并且支持断点续传。
"""

import os
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODELS = [
    (
        "emotion_hsemotion_b0.onnx",
        16_000_000,
        [
            "https://raw.githubusercontent.com/av-savchenko/face-emotion-recognition/"
            "main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
            "https://github.com/av-savchenko/face-emotion-recognition/raw/main/"
            "models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
        ],
        "HSEmotion EfficientNet-B0 情绪模型（8 类）",
    ),
    (
        "face_landmarker.task",
        3_500_000,
        [
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task",
            "https://cdn.jsdelivr.net/gh/google-ai-edge/mediapipe-samples@main/"
            "examples/face_landmarker/python/face_landmarker.task",
        ],
        "MediaPipe FaceLandmarker（478 关键点 + 头部姿态）",
    ),
    (
        "face_detection_yunet_2023mar.onnx",
        200_000,
        [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
        "YuNet 人脸检测（MediaPipe 不可用时的兜底）",
    ),
    (
        "anime_seg.onnx",
        170_000_000,
        [
            "https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx",
            "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",
        ],
        "动漫头像抠图（只在生成头套素材时用一次）",
    ),
]


def fetch(url: str, dest: str, min_size: int) -> bool:
    """流式下载 + 断点续传，成功返回 True。"""
    tmp = dest + ".part"
    for attempt in range(4):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if have >= min_size:
            break
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if (have and r.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(tmp, mode) as f:
                    while True:
                        chunk = r.read(1 << 19)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if have % (8 << 20) < (1 << 19):
                            print(f"\r  {have / 1048576:6.1f} MB", end="", flush=True)
            print()
        except Exception as exc:  # noqa: BLE001
            print(f"\n  [重试 {attempt + 1}] {exc}")
            time.sleep(2)

    if os.path.exists(tmp) and os.path.getsize(tmp) >= min_size:
        os.replace(tmp, dest)
        return True
    return False


def main() -> int:
    print("检查模型文件…")
    for name, min_size, urls, desc in MODELS:
        dest = os.path.join(MODEL_DIR, name)
        if os.path.exists(dest) and os.path.getsize(dest) >= min_size:
            print(f"[跳过] {name} 已存在 ({os.path.getsize(dest) / 1048576:.1f} MB)")
            continue
        print(f"[下载] {name} — {desc}")
        ok = False
        for url in urls:
            if fetch(url, dest, min_size):
                ok = True
                break
            print("  换个地址重试…")
        if ok:
            print(f"[完成] {name} ({os.path.getsize(dest) / 1048576:.1f} MB)")
        else:
            print(f"[失败] {name}：所有地址都下载失败，可以手动下载后放进 models/")
            return 1

    print("\n全部模型就绪 ✅")
    if not os.path.exists(os.path.join(BASE, "static", "masks", "masks.json")):
        print("接着生成头套素材:  python tools/build_masks.py")
    print("然后运行:  python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
