"""
tools/segment_masks.py
======================
把头套原图抠成透明底 PNG，供后续标定和裁切使用。

用法:
    python tools/segment_masks.py

输出: _work/cut/<name>.png  (RGBA, 与原图同尺寸)
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

SEG_MODEL = os.path.join(BASE, "models", "anime_seg.onnx")

# 情绪 id -> 原图（igve 目录下）
# 4.png / 8.png 分辨率过低（254x258、137x147）且是全身体态，抠图会切断头发，
# 因此这两类改用同风格重制图（gen_*.png）。
SOURCES = {
    "neutral": "1.png",
    "surprise": "2.png",
    "sadness": "3.png",
    "happiness": "gen_happiness.png",
    "anger": "6.png",
    "contempt": "7.png",
    "disgust": "gen_disgust.png",
    "fear": "9.png",
}


def load_session():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(SEG_MODEL, sess_options=opts,
                               providers=["CPUExecutionProvider"])


def anime_alpha(sess, img: np.ndarray) -> np.ndarray:
    """isnet 动漫抠图，返回 0~1 的 alpha（与原图同尺寸）。"""
    h, w = img.shape[:2]
    x = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    x = x.astype(np.float32) / 255.0
    x = (x - 0.5).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0)


def grabcut_alpha(img: np.ndarray, rect_scale=(0.10, 0.02, 0.80, 0.92)) -> np.ndarray:
    """颜色对比明显时用 GrabCut 兜底。"""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    x, y, rw, rh = rect_scale
    rect = (int(w * x), int(h * y), int(w * rw), int(h * rh))
    cv2.grabCut(img, mask, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    a = np.where((mask == 2) | (mask == 0), 0.0, 1.0).astype(np.float32)
    return cv2.GaussianBlur(a, (7, 7), 0)


def clean_alpha(a: np.ndarray) -> np.ndarray:
    """去掉零星噪点：只保留与主体相交的连通块。"""
    binary = (a > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return a
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mx, my = stats[main, cv2.CC_STAT_LEFT], stats[main, cv2.CC_STAT_TOP]
    mw, mh = stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT]
    keep = np.zeros_like(binary)
    keep[labels == main] = 1
    for i in range(1, n):
        if i == main:
            continue
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        # 与主体框有重叠（发梢、耳朵分离块）才保留
        if x < mx + mw and x + w > mx and y < my + mh and y + h > my:
            keep[labels == i] = 1
    return a * keep.astype(np.float32)


def main() -> int:
    if not os.path.exists(SEG_MODEL):
        print(f"[err] 缺少抠图模型: {SEG_MODEL}")
        print("      运行 python download_models.py 获取")
        return 1

    sess = load_session()
    out_dir = os.path.join(BASE, "_work", "cut")
    os.makedirs(out_dir, exist_ok=True)

    for key, fname in SOURCES.items():
        path = os.path.join(BASE, "igve", fname)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] {key}: 找不到 {fname}")
            continue

        h, w = img.shape[:2]
        # 小图先放大再抠，模型对大图更稳
        up = 4 if max(h, w) < 400 else 1
        if up > 1:
            img = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_LANCZOS4)

        a = anime_alpha(sess, img)
        if a.mean() < 0.05 or a.mean() > 0.95:
            print(f"[warn] {key} 分割异常 (mean={a.mean():.2f})，改用 GrabCut")
            a = grabcut_alpha(img)
        a = clean_alpha(a)

        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = (a * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"{key}.png"), rgba)
        print(f"[ok] {key:9s} <- {fname:8s} {img.shape[1]}x{img.shape[0]} "
              f"前景占比 {(a > 0.5).mean():.2f}")

    print("\n完成，输出目录: _work/cut/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
