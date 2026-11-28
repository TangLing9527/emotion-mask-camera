"""
tools/detect_anchors.py
=======================
自动估计每张头套原图的眼睛中心（头套贴合只需要左右眼两个锚点）。

思路：二次元头像里眼睛有「深色睫毛弧 + 高饱和虹膜」两个强特征，
在图像上半部分按面积挑出左右两个对称色块，取其中点。

结果写入 tools/anchors.json，可以手工改；build_masks.py 会优先读这个文件。

用法:
    python tools/detect_anchors.py
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT_DIR = os.path.join(BASE, "_work", "cut")
OUT_JSON = os.path.join(BASE, "tools", "anchors.json")

KEYS = ["neutral", "surprise", "sadness", "happiness",
        "anger", "contempt", "disgust", "fear"]


def _blobs(mask: np.ndarray, min_area: float) -> list[tuple[float, float, float]]:
    """返回 [(cx, cy, area), ...]，按面积降序。"""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        out.append((float(cents[i][0]), float(cents[i][1]), area))
    out.sort(key=lambda t: -t[2])
    return out


def estimate_eyes(rgba: np.ndarray) -> tuple[list[float], list[float], str]:
    """返回 (eye_a, eye_b, 来源说明)，坐标是像素。"""
    h, w = rgba.shape[:2]
    bgr = rgba[:, :, :3]
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    if alpha.mean() < 0.05:
        alpha = np.ones_like(alpha)

    # ---- 1) 高饱和虹膜（橙色/琥珀色）----
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    iris = (((H > 5) & (H < 32) & (S > 110) & (V > 110)) & (alpha > 0.5)).astype(np.uint8)
    iris[: int(h * 0.30)] = 0          # 顶部是护目镜/发带，金色很容易被误判成虹膜
    iris[int(h * 0.82):] = 0
    iris = cv2.morphologyEx(iris, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    cand = _blobs(iris, h * w * 0.0015)
    pair = _pick_pair(cand, w, h)
    if pair:
        return pair[0], pair[1], "iris"

    # ---- 2) 深色睫毛/眼线 ----
    dark = ((V < 95) & (alpha > 0.5)).astype(np.uint8)
    dark[: int(h * 0.30)] = 0
    dark[int(h * 0.80):] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cand = _blobs(dark, h * w * 0.0025)
    pair = _pick_pair(cand, w, h)
    if pair:
        return pair[0], pair[1], "lash"

    # ---- 3) 兜底：按常见比例猜 ----
    return ([w * 0.36, h * 0.52], [w * 0.64, h * 0.52], "guess")


def _pick_pair(cand, w: int, h: int):
    """从候选块里挑出左右各一个、高度接近、水平分开的一对。"""
    best = None
    for i in range(len(cand)):
        for j in range(len(cand)):
            if i == j:
                continue
            ax, ay, aa = cand[i]
            bx, by, ba = cand[j]
            if ax >= bx:
                continue
            dy = abs(ay - by)
            dx = bx - ax
            if dy > h * 0.10 or dx < w * 0.12 or dx > w * 0.72:
                continue
            if (ay + by) / 2 < h * 0.35:      # 眼睛不会这么靠上
                continue
            # 两个块大小尽量接近、越靠中间越好
            score = (min(aa, ba) / max(aa, ba)) * 2.0 - dy / (h * 0.10) \
                - abs((ax + bx) / 2 - w / 2) / w
            if best is None or score > best[0]:
                best = (score, [ax, ay], [bx, by])
    return (best[1], best[2]) if best else None


def main() -> int:
    if not os.path.isdir(CUT_DIR):
        print("先运行 tools/segment_masks.py")
        return 1

    result: dict[str, dict] = {}
    for key in KEYS:
        path = os.path.join(CUT_DIR, f"{key}.png")
        if not os.path.exists(path):
            print(f"[skip] {key}")
            continue
        rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        h, w = rgba.shape[:2]
        a, b, src = estimate_eyes(rgba)
        result[key] = {
            "eye_a": [round(a[0] / w, 4), round(a[1] / h, 4)],
            "eye_b": [round(b[0] / w, 4), round(b[1] / h, 4)],
            "source": src,
        }
        print(f"{key:9s} {src:5s} eye_a={result[key]['eye_a']} "
              f"eye_b={result[key]['eye_b']}  ({w}x{h})")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n写入 {OUT_JSON}")

    # 画一张校验图
    _debug_sheet(result)
    return 0


def _debug_sheet(result: dict) -> None:
    CELL = 420
    sheet = np.full((CELL * 2, CELL * 4, 3), 245, np.uint8)
    for i, key in enumerate(KEYS):
        path = os.path.join(CUT_DIR, f"{key}.png")
        if not os.path.exists(path) or key not in result:
            continue
        rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        h, w = rgba.shape[:2]
        # 裁掉底部身体，和最终成品一致
        info = result[key]
        ey = (info["eye_a"][1] + info["eye_b"][1]) / 2 * h
        cut = int(min(h, ey + (info["eye_b"][0] - info["eye_a"][0]) * w * 1.55))
        rgba = rgba[:cut]

        s = (CELL - 30) / max(rgba.shape[:2])
        im = cv2.resize(rgba, (int(rgba.shape[1] * s), int(rgba.shape[0] * s)),
                        interpolation=cv2.INTER_AREA)
        hh, ww = im.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww]
        chk = np.where((((yy // 12) + (xx // 12)) % 2 == 0)[..., None], 200, 255).astype(np.uint8)
        al = im[:, :, 3:4].astype(np.float32) / 255
        comp = (im[:, :, :3] * al + chk * (1 - al)).astype(np.uint8)

        r, c = divmod(i, 4)
        y0, x0 = r * CELL + 30, c * CELL + 12
        sheet[y0:y0 + hh, x0:x0 + ww] = comp

        for name, color in (("eye_a", (60, 60, 220)), ("eye_b", (60, 60, 220))):
            px = int(info[name][0] * ww)
            py = int(info[name][1] * hh)
            cv2.drawMarker(sheet, (x0 + px, y0 + py), color, cv2.MARKER_CROSS, 26, 2)
            cv2.circle(sheet, (x0 + px, y0 + py), 11, color, 2)
        cv2.putText(sheet, f"{key} [{info['source']}]", (c * CELL + 12, r * CELL + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    out = os.path.join(BASE, "_work", "anchors_check.jpg")
    cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"校验图: {out}")


if __name__ == "__main__":
    sys.exit(main())
