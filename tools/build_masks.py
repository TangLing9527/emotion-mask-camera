"""
tools/build_masks.py
====================
把抠好的透明底原图加工成可直接贴脸的头套素材。

做的事情:
  1. 按眼睛位置向下裁掉身体，只留「头 + 头发」
  2. 边缘羽化，底部做渐隐，避免出现生硬切线
  3. 统一缩放，输出 static/masks/<emotion>.png
  4. 写 static/masks/masks.json（含两只眼睛在 PNG 内的归一化坐标）

用法:
    python tools/build_masks.py           # 生成素材
    python tools/build_masks.py --preview # 额外把人脸合成预览图存到 _work/
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT_DIR = os.path.join(BASE, "_work", "cut")
OUT_DIR = os.path.join(BASE, "static", "masks")
ANCHOR_JSON = os.path.join(BASE, "tools", "anchors.json")

KEYS = ["neutral", "happiness", "surprise", "sadness",
        "anger", "disgust", "fear", "contempt"]
ZH = {"neutral": "平静", "happiness": "开心", "surprise": "惊讶", "sadness": "难过",
      "anger": "生气", "disgust": "厌恶", "fear": "害怕", "contempt": "轻蔑"}

MAX_SIDE = 1024          # 输出素材最长边
CUT_BELOW_EYES = 1.15    # 下巴以下保留距离 = 1.15 × 眼间距（约在脖颈处收边）
FEATHER_BOTTOM = 0.022   # 底边羽化带宽度（相对素材高度），窄一些避免半透明鬼影
ARC_DEPTH = 0.04         # 底边弧形：中间比两侧多留 4% 高度，贴合下颌轮廓
TOP_FADE = 0.07          # 原图顶部被裁到时，顶部同样做渐隐
DEFAULT_SCALE = 1.85      # 基准放大倍数（对应 REF_RATIO 那张头套）
REF_RATIO = 2.80          # 参考头套的「头宽 / 眼间距」；其余按平方根微调，视觉大小就一致了
DEFAULT_DY = 0.50        # 默认垂直偏移（单位：眼间距，正值往下）
PAD = 0.015              # 四周留白


def load_anchors() -> dict:
    if not os.path.exists(ANCHOR_JSON):
        raise SystemExit("缺少 tools/anchors.json，先运行 tools/detect_anchors.py")
    with open(ANCHOR_JSON, encoding="utf-8") as f:
        return json.load(f)


def _arc_bottom_fade(alpha: np.ndarray) -> np.ndarray:
    """底边按「中间低、两侧高」的弧形渐隐，像头套包住脖子的轮廓。"""
    h, w = alpha.shape[:2]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    # 每列的截止位置：中心 1.0，两侧 1.0 - ARC_DEPTH
    limit = 1.0 - ARC_DEPTH * (xs ** 2)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    band = np.maximum(FEATHER_BOTTOM, 1e-3)
    t = np.clip((limit[None, :] - ys) / band, 0.0, 1.0)
    ramp = t * t * (3 - 2 * t)          # smoothstep
    return alpha * ramp.astype(np.float32)


def _top_fade(alpha: np.ndarray) -> np.ndarray:
    """原图顶部被裁到时，顶部做短渐隐，避免出现一条直线。"""
    if alpha.shape[0] < 8:
        return alpha
    if (alpha[0] > 0.3).mean() < 0.04:
        return alpha
    h = alpha.shape[0]
    band = max(3, int(h * TOP_FADE))
    ramp = np.ones(h, np.float32)
    ramp[:band] = np.linspace(0.0, 1.0, band) ** 0.8
    return alpha * ramp[:, None]


def _neck_fade(crop: np.ndarray, alpha: np.ndarray, eye_mid_y: float,
               inter: float, top: int) -> tuple[np.ndarray, np.ndarray]:
    """下巴以下做「肤色填充 + U 形渐隐」。

    直着切会像纸片被剪断，所以让过渡带中间宽、两侧窄，
    收边自然形成下颌的弧线；同时把衣领染成肤色，避免白条和灰雾。
    """
    ch, cw = alpha.shape[:2]
    band = max(8.0, inter * 0.30)
    depth = band * (1.0 - 0.55 * np.linspace(-1, 1, cw, dtype=np.float32) ** 2)  # 中间更深
    ys = np.arange(ch, dtype=np.float32)[:, None]
    start = ch - depth[None, :]
    t = np.clip((ys - start) / np.maximum(depth[None, :], 1.0), 0, 1)
    t = t * t * (3 - 2 * t)

    # 取脸颊处的肤色（左右各采一块，避开中间的嘴和下方的衣领）
    cy = int(eye_mid_y - top + inter * 0.34)
    r = max(4, int(inter * 0.09))
    samples = []
    for fx in (0.30, 0.70):
        cx = int(cw * fx)
        y_lo, y_hi = max(0, cy - r), min(ch, cy + r)
        x_lo, x_hi = max(0, cx - r), min(cw, cx + r)
        if y_hi > y_lo and x_hi > x_lo:
            samples.append(crop[y_lo:y_hi, x_lo:x_hi, :3].reshape(-1, 3))
    skin = (np.median(np.vstack(samples), axis=0).astype(np.float32)
            if samples else np.array([205, 200, 215], np.float32))

    rgb = crop.astype(np.float32)
    tw = t[..., None]
    rgb[:, :, :3] = rgb[:, :, :3] * (1 - 0.95 * tw) + skin[None, None, :] * (0.95 * tw)
    # 越靠外越暗一点，读起来像下巴的阴影而不是灰雾
    rgb[:, :, :3] *= (1.0 - 0.22 * tw ** 2)

    alpha = alpha * (1.0 - t) ** 1.15
    return rgb, alpha


def _auto_tone(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """压平各张原图的明暗差异：对比度偏低时做一次温和的自动色阶 + 轻微提饱和。"""
    m = alpha > 0.5
    if m.sum() < 500:
        return rgb
    bgr = rgb[:, :, :3]
    px = bgr[m]
    lum = px @ np.array([0.114, 0.587, 0.299], np.float32)
    lo, hi = np.percentile(lum, 2), np.percentile(lum, 98)
    span = max(1.0, hi - lo)
    if span > 215:
        stretch = 1.0
    else:
        stretch = 1.0 + (215 - span) / 215 * 0.75     # 越平越用力，最多 1.75 倍
    gain = (238 - 8) / span * stretch
    out = (bgr.astype(np.float32) - lo) * gain + 10.0
    out = np.clip(out, 0, 255)

    # 饱和度轻微提升，让偏灰的截图更接近其它素材
    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.10, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # 只作用在实心区域，半透明边缘保持原样
    w = np.clip((alpha - 0.5) / 0.35, 0, 1)[..., None]
    merged = bgr * (1 - w) + out * w
    result = rgb.copy()
    result[:, :, :3] = merged
    return result


def build_one(key: str, anchors: dict) -> dict | None:
    path = os.path.join(CUT_DIR, f"{key}.png")
    if not os.path.exists(path):
        print(f"[skip] {key}: 没有抠图结果")
        return None

    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if rgba.shape[2] == 3:
        rgba = cv2.cvtColor(rgba, cv2.COLOR_BGR2BGRA)
    h, w = rgba.shape[:2]

    ax, ay = anchors["eye_a"][0] * w, anchors["eye_a"][1] * h
    bx, by = anchors["eye_b"][0] * w, anchors["eye_b"][1] * h
    eye_mid_y = (ay + by) / 2.0
    inter = float(np.hypot(bx - ax, by - ay))
    if inter < 8:
        print(f"[warn] {key}: 眼间距异常，跳过")
        return None

    # ---- 前景包围盒 ----
    cut_k = float(anchors.get("cut", CUT_BELOW_EYES))
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(ys) == 0:
        print(f"[warn] {key}: 全透明，跳过")
        return None
    top = max(0, int(ys.min() - h * PAD))
    bottom = min(h, int(min(h, eye_mid_y + inter * cut_k)))
    left = max(0, int(xs.min() - w * PAD))
    right = min(w, int(xs.max() + w * PAD))
    if bottom - top < 40 or right - left < 40:
        print(f"[warn] {key}: 裁切区域太小，跳过")
        return None

    crop = rgba[top:bottom, left:right].astype(np.float32)
    ch, cw = crop.shape[:2]
    alpha = crop[:, :, 3] / 255.0

    # ---- 边缘处理：先轻微收一圈去掉背景残色，再羽化 ----
    er = max(1, int(round(min(cw, ch) * 0.003)))
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8), iterations=er)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.6, min(cw, ch) * 0.0015))

    # ---- 下巴以下肤色过渡（吃掉衣领）+ 顶部收边 ----
    rgb, alpha = _neck_fade(crop, alpha, eye_mid_y, inter, top)
    rgb = _auto_tone(rgb, alpha)
    alpha = _top_fade(alpha)

    out = np.dstack([rgb[:, :, :3], np.clip(alpha * 255, 0, 255)]).astype(np.uint8)

    # ---- 统一尺寸 ----
    scale = MAX_SIDE / max(out.shape[:2])
    if scale < 1 or max(out.shape[:2]) < 640:
        nw = max(1, int(round(out.shape[1] * scale)))
        nh = max(1, int(round(out.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
        out = cv2.resize(out, (nw, nh), interpolation=interp)

    os.makedirs(OUT_DIR, exist_ok=True)
    fname = f"{key}.png"
    cv2.imwrite(os.path.join(OUT_DIR, fname), out)

    oh, ow = out.shape[:2]
    # 锚点换算到裁切 + 缩放后的坐标
    def rel(px: float, py: float) -> list[float]:
        return [round((px - left) * ow / cw / ow, 5), round((py - top) * oh / ch / oh, 5)]

    item = {
        "file": fname,
        "zh": ZH[key],
        "width": ow,
        "height": oh,
        "anchor": {
            "eye_a": rel(ax, ay),
            "eye_b": rel(bx, by),
        },
        "interocular": round(inter * (ow / cw) / ow, 5),
        # 贴合参数：scale 是叠到人脸上的放大倍数，dy 用眼间距为单位（负值往上）
        "scale": round(DEFAULT_SCALE * (REF_RATIO / max(0.8, ow / (inter * ow / cw))) ** 0.5, 3),
        "dy": DEFAULT_DY,
    }
    print(f"[ok] {key:9s} {ow}x{oh}  眼间距 {item['interocular']*ow:.0f}px")
    return item


def preview(items: dict) -> None:
    """用真实人脸验证「相似变换 + 缩放 + 垂直偏移」，输出合成预览。"""
    sys.path.insert(0, BASE)
    from emotion_engine import get_engine

    engine = get_engine()
    keys = ["neutral", "happiness", "surprise", "sadness",
            "anger", "disgust", "fear", "contempt"]
    tiles = []
    for key in keys:
        img = cv2.imread(os.path.join(BASE, "testdata", "lena.jpg"))
        faces = engine.detect(img)
        if not faces:
            continue
        f = faces[0]
        it = items[key]
        mask = cv2.imread(os.path.join(OUT_DIR, it["file"]), cv2.IMREAD_UNCHANGED)
        mh, mw = mask.shape[:2]

        src = np.array([[it["anchor"]["eye_a"][0] * mw, it["anchor"]["eye_a"][1] * mh],
                        [it["anchor"]["eye_b"][0] * mw, it["anchor"]["eye_b"][1] * mh]], np.float32)
        dst = np.array([f["anchors"]["eye_a"], f["anchors"]["eye_b"]], np.float32)
        mid = dst.mean(0)
        inter = float(np.linalg.norm(dst[1] - dst[0]))
        s = it["scale"]
        dst = mid + (dst - mid) * s + np.array([0.0, inter * it["dy"]], np.float32)
        M = _similarity(src, dst)

        h, w = img.shape[:2]
        warped = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = (warped[:, :, 3:4].astype(np.float32) / 255)
        canvas = img.astype(np.float32) * (1 - a) + warped[:, :, :3].astype(np.float32) * a
        canvas = canvas.astype(np.uint8)

        cx, cy = int(f["oval"][0] + f["oval"][2] / 2), int(f["oval"][1] + f["oval"][3] / 2)
        R = int(max(f["oval"][2], f["oval"][3]) * 2.4)
        x0, y0 = max(0, cx - R), max(0, cy - R)
        x1, y1 = min(w, cx + R), min(h, cy + R)
        tile = canvas[y0:y1, x0:x1]
        tile = cv2.resize(tile, (300, int(300 * tile.shape[0] / tile.shape[1])))
        cv2.putText(tile, key, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        tiles.append(tile)

    if tiles:
        sheet = np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 6, cv2.BORDER_CONSTANT,
                                              value=(255, 255, 255)) for t in tiles])
        out = os.path.join(BASE, "_work", "mask_preview.jpg")
        cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"预览: {out}")


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """两组点之间的相似变换（尺度 + 旋转 + 平移），返回 2x3。"""
    sc, dc = src.mean(0), dst.mean(0)
    s, d = src - sc, dst - dc
    denom = float((s ** 2).sum())
    if denom < 1e-6:
        return np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    scale = float(np.sqrt((d ** 2).sum() / denom))
    dot = float((s * d).sum())
    cross = float((s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum())
    theta = np.arctan2(cross, dot)
    c, si = np.cos(theta) * scale, np.sin(theta) * scale
    R = np.array([[c, -si], [si, c]], np.float32)
    t = dc - R @ sc
    return np.hstack([R, t[:, None]]).astype(np.float32)


def main() -> int:
    anchors = load_anchors()
    items: dict[str, dict] = {}
    for key in KEYS:
        if key not in anchors:
            print(f"[skip] {key}: anchors.json 里没有")
            continue
        item = build_one(key, anchors[key])
        if item:
            items[key] = item

    manifest = {
        "version": 2,
        "note": "锚点为归一化坐标(0~1)，frontend 用相似变换把 eye_a/eye_b 对齐到检测到的双眼",
        "items": items,
    }
    with open(os.path.join(OUT_DIR, "masks.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n写入 {os.path.join(OUT_DIR, 'masks.json')}  （{len(items)} 个头套）")

    if "--preview" in sys.argv:
        preview(items)
    return 0


if __name__ == "__main__":
    sys.exit(main())
