"""
emotion_engine.py
=================
人脸检测 + 面部关键点 + 表情情绪识别的核心推理模块。

模型:
  1. MediaPipe FaceLandmarker   -> 人脸检测 + 478 关键点 + 头部姿态 + 52 混合表情系数
     (models/face_landmarker.task)
  2. HSEmotion EfficientNet-B0  -> 8 类情绪分类, AffectNet/AFEW 训练
     (models/emotion_hsemotion_b0.onnx)

没有 MediaPipe 时自动退化为 YuNet 5 关键点检测（精度略降，但功能不缺）。

只依赖 opencv-python + onnxruntime + mediapipe + numpy, 纯 CPU 推理。
"""

from __future__ import annotations

import base64
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
EMOTION_MODEL = os.path.join(MODEL_DIR, "emotion_hsemotion_b0.onnx")
FACE_MODEL = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
LANDMARK_MODEL = os.path.join(MODEL_DIR, "face_landmarker.task")

# --------------------------------------------------------------------------- #
# 类别定义
# --------------------------------------------------------------------------- #
# HSEmotion (affectnet_emotions) 输出的固定顺序, 不可改动
MODEL_CLASSES = ["anger", "contempt", "disgust", "fear",
                 "happiness", "neutral", "sadness", "surprise"]

# 前端展示顺序（平静优先，符合阅读习惯）
LABELS_EN = ["neutral", "happiness", "surprise", "sadness",
             "anger", "disgust", "fear", "contempt"]

EMOTION_META: dict[str, dict[str, str]] = {
    "neutral":   {"zh": "平静", "emoji": "😐", "color": "#64748b",
                  "desc": "情绪平稳，面部肌肉放松"},
    "happiness": {"zh": "开心", "emoji": "😄", "color": "#f59e0b",
                  "desc": "嘴角上扬、脸颊收紧，典型笑容特征"},
    "surprise":  {"zh": "惊讶", "emoji": "😲", "color": "#8b5cf6",
                  "desc": "眉毛高抬、眼睛睁大、嘴巴张开"},
    "sadness":   {"zh": "难过", "emoji": "😢", "color": "#3b82f6",
                  "desc": "嘴角下垂、眉头内侧上抬"},
    "anger":     {"zh": "生气", "emoji": "😠", "color": "#ef4444",
                  "desc": "眉头紧压、嘴唇收紧、下颌用力"},
    "disgust":   {"zh": "厌恶", "emoji": "🤢", "color": "#84cc16",
                  "desc": "鼻梁皱起、上唇上抬"},
    "fear":      {"zh": "害怕", "emoji": "😨", "color": "#a855f7",
                  "desc": "眉毛上扬并收紧、眼睛瞪大"},
    "contempt":  {"zh": "轻蔑", "emoji": "😏", "color": "#0d9488",
                  "desc": "单侧嘴角上挑，不对称表情"},
}

# 情绪 -> 头套素材 id（没有对应素材的情绪在此归并）
MASK_FOR_EMOTION = {
    "neutral": "neutral",
    "happiness": "happiness",
    "surprise": "surprise",
    "sadness": "sadness",
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "contempt": "contempt",
}

# 224x224 表情输入画布
CANVAS = 224
# 人脸框（oval）在画布中的占比与上抬量：框放大到画布的 94%，中心上移 6% 以纳入额头
ALIGN_FILL = 0.94
ALIGN_W_EXPAND = 1.34
ALIGN_H_EXPAND = 1.46
ALIGN_LIFT = 0.07

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# MediaPipe 478 关键点中用到的索引
IDX_R_EYE_OUT, IDX_R_EYE_IN = 33, 133
IDX_L_EYE_IN, IDX_L_EYE_OUT = 362, 263
IDX_R_IRIS, IDX_L_IRIS = 468, 473
IDX_MOUTH_L, IDX_MOUTH_R = 61, 291
IDX_CHIN, IDX_FOREHEAD, IDX_NOSE = 152, 10, 1
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (e.sum() + 1e-9)


_FONT_CACHE: dict[int, Any] = {}


def _load_font(size: int):
    """加载一个支持中文的系统字体（带缓存）。"""
    from PIL import ImageFont

    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    windir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = [os.path.join(windir, "Fonts", n)
                  for n in ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc")]
    candidates += ["/System/Library/Fonts/PingFang.ttc",
                   "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]

    font = None
    for c in candidates:
        if os.path.exists(c):
            try:
                font = ImageFont.truetype(c, size)
                break
            except Exception:  # noqa: BLE001
                continue
    if font is None:
        font = ImageFont.load_default()

    _FONT_CACHE[size] = font
    return font


class EmotionEngine:
    """线程安全的人脸情绪识别引擎（单例使用）。"""

    def __init__(self, det_threshold: float = 0.33, max_faces: int = 6) -> None:
        if not os.path.exists(EMOTION_MODEL):
            raise FileNotFoundError(
                f"缺少模型文件: {EMOTION_MODEL}\n请先运行 python download_models.py 下载模型。")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(2, os.cpu_count() or 2)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            EMOTION_MODEL, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self._lock = threading.Lock()
        self.max_faces = max_faces
        self.det_threshold = det_threshold

        # --- 关键点后端：优先 MediaPipe，失败退化到 YuNet ---
        self._lm = None
        self.backend = "yunet"
        if os.path.exists(LANDMARK_MODEL):
            try:
                import mediapipe as mp  # noqa: F401
                from mediapipe.tasks.python import BaseOptions, vision

                self._mp = mp
                self._vision = vision
                self._lm = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=LANDMARK_MODEL),
                        running_mode=vision.RunningMode.IMAGE,
                        num_faces=max_faces,
                        min_face_detection_confidence=det_threshold,
                        min_face_presence_confidence=det_threshold,
                        min_tracking_confidence=0.4,
                        output_face_blendshapes=False,
                        output_facial_transformation_matrixes=True,
                    ))
                self.backend = "mediapipe"
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] MediaPipe 关键点不可用，退化到 YuNet: {exc}")

        if self.backend == "yunet":
            if not os.path.exists(FACE_MODEL):
                raise FileNotFoundError(f"缺少模型文件: {FACE_MODEL}")
            self._det = cv2.FaceDetectorYN.create(
                FACE_MODEL, "", (320, 320), det_threshold, 0.3, max_faces)

        self.warmup()

    # ------------------------------------------------------------------ #
    # 基础工具
    # ------------------------------------------------------------------ #
    def warmup(self) -> None:
        dummy = np.zeros((1, 3, CANVAS, CANVAS), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        blank = np.zeros((320, 320, 3), dtype=np.uint8)
        try:
            self.detect(blank)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def decode_image(data: bytes) -> np.ndarray:
        """把上传的二进制图片解码成 BGR ndarray（支持中文路径/透明 PNG）。"""
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解析这张图片，请换一张 JPG / PNG 试试")
        return img

    @staticmethod
    def decode_data_url(data_url: str) -> np.ndarray:
        """解析前端 canvas 传来的 data:image/jpeg;base64,... """
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        return EmotionEngine.decode_image(base64.b64decode(data_url))

    # ------------------------------------------------------------------ #
    # 人脸检测 + 关键点
    # ------------------------------------------------------------------ #
    def detect(self, img: np.ndarray) -> list[dict[str, Any]]:
        """返回人脸列表，每项含 box 与 5 个锚点（像素坐标）。"""
        if self.backend == "mediapipe":
            return self._detect_mediapipe(img)
        return self._detect_yunet(img)

    def _detect_mediapipe(self, img: np.ndarray) -> list[dict[str, Any]]:
        h, w = img.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            res = self._lm.detect(mp_img)
        if not res.face_landmarks:
            return []

        faces: list[dict[str, Any]] = []
        for i, lm in enumerate(res.face_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
            if len(pts) < 478:
                # 极少数情况下没有虹膜点，用眼角中点兜底
                eye_a = (pts[IDX_R_EYE_OUT] + pts[IDX_R_EYE_IN]) / 2
                eye_b = (pts[IDX_L_EYE_IN] + pts[IDX_L_EYE_OUT]) / 2
            else:
                eye_a, eye_b = pts[IDX_R_IRIS], pts[IDX_L_IRIS]
            if eye_a[0] > eye_b[0]:          # 统一成 图左眼 / 图右眼
                eye_a, eye_b = eye_b, eye_a

            mouth_c = (pts[IDX_MOUTH_L] + pts[IDX_MOUTH_R]) / 2
            chin = pts[IDX_CHIN]
            top = pts[IDX_FOREHEAD]
            nose = pts[IDX_NOSE]

            oval = pts[FACE_OVAL]
            x0, y0 = oval.min(axis=0)
            x1, y1 = oval.max(axis=0)
            # 往上再放一点，把额头算进人脸框
            y0 = y0 - (y1 - y0) * 0.18
            box = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]

            yaw = pitch = roll = 0.0
            if res.facial_transformation_matrixes:
                m = np.array(res.facial_transformation_matrixes[i])
                roll = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
                yaw = float(np.degrees(np.arctan2(-m[2, 0], np.hypot(m[2, 1], m[2, 2]))))
                pitch = float(np.degrees(np.arctan2(m[2, 1], m[2, 2])))

            faces.append({
                "box": box,
                "oval": [float(x0), float(y0 + (y1 - y0) * 0.18), float(x1 - x0), float(y1 - y0)],
                "anchors": {
                    "eye_a": [float(eye_a[0]), float(eye_a[1])],
                    "eye_b": [float(eye_b[0]), float(eye_b[1])],
                    "mouth": [float(mouth_c[0]), float(mouth_c[1])],
                    "chin": [float(chin[0]), float(chin[1])],
                    "top": [float(top[0]), float(top[1])],
                    "nose": [float(nose[0]), float(nose[1])],
                },
                "pose": {"yaw": round(yaw, 1), "pitch": round(pitch, 1),
                         "roll": round(roll, 1)},
                "det_score": 1.0,
            })
        return faces

    def _detect_yunet(self, img: np.ndarray) -> list[dict[str, Any]]:
        h, w = img.shape[:2]
        with self._lock:
            self._det.setInputSize((w, h))
            _, faces = self._det.detect(img)
        if faces is None:
            return []

        out: list[dict[str, Any]] = []
        for f in faces:
            if min(f[2], f[3]) < 24:
                continue
            x, y, bw, bh = [float(v) for v in f[:4]]
            pts = f[4:14].reshape(5, 2).astype(np.float32)
            # YuNet 顺序: 右眼, 左眼, 鼻尖, 右嘴角, 左嘴角
            eye_a, eye_b = (pts[0], pts[1]) if pts[0][0] < pts[1][0] else (pts[1], pts[0])
            mouth_c = (pts[3] + pts[4]) / 2
            eye_mid = (eye_a + eye_b) / 2
            chin = mouth_c + (mouth_c - eye_mid) * 0.62
            top = eye_mid - (mouth_c - eye_mid) * 0.95
            out.append({
                "box": [x, y, bw, bh],
                "oval": [x, y, bw, bh],
                "anchors": {
                    "eye_a": [float(eye_a[0]), float(eye_a[1])],
                    "eye_b": [float(eye_b[0]), float(eye_b[1])],
                    "mouth": [float(mouth_c[0]), float(mouth_c[1])],
                    "chin": [float(chin[0]), float(chin[1])],
                    "top": [float(top[0]), float(top[1])],
                    "nose": [float(pts[2][0]), float(pts[2][1])],
                },
                "pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                "det_score": round(float(f[14]), 3),
            })
        return out

    # ------------------------------------------------------------------ #
    # 表情分类
    # ------------------------------------------------------------------ #
    def _align(self, img: np.ndarray, face: dict) -> np.ndarray:
        """绕人脸中心做「摆正 + 缩放 + 平移」，一步直接裁出 224x224 表情输入。

        以人脸框（oval）为基准而不是固定五官模板，对不同脸型都稳定：
        先把双眼连线转平，再把人脸框放大到画布的 94%，中心上移一点把额头包进来。
        """
        ox, oy, ow, oh = face["oval"]
        a = face["anchors"]["eye_a"]
        b = face["anchors"]["eye_b"]
        angle = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))

        cx = ox + ow / 2.0
        cy = oy + oh / 2.0 - oh * ALIGN_LIFT
        span = max(ow * ALIGN_W_EXPAND, oh * ALIGN_H_EXPAND)
        scale_m = (CANVAS * ALIGN_FILL) / max(span, 8.0)

        M = cv2.getRotationMatrix2D((cx, cy), angle, scale_m)
        M[0, 2] += CANVAS / 2.0 - cx
        M[1, 2] += CANVAS / 2.0 - cy
        return cv2.warpAffine(img, M, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def classify(self, face_rgb: np.ndarray) -> np.ndarray:
        """输入已对齐的 224x224 BGR 人脸, 返回 8 类概率（MODEL_CLASSES 顺序）。"""
        x = face_rgb.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = self.session.run(None, {self.input_name: x})[0][0]
        return _softmax(out)

    # ------------------------------------------------------------------ #
    # 对外主接口
    # ------------------------------------------------------------------ #
    def analyze(self, img: np.ndarray, max_side: int = 960,
                annotate: bool = True) -> dict[str, Any]:
        """分析一张图片，返回人脸位置、情绪、概率、锚点和（可选的）标注图。"""
        t0 = time.perf_counter()

        h, w = img.shape[:2]
        scale = 1.0
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        detected = self.detect(img)
        results: list[dict[str, Any]] = []

        for face in detected:
            crop = self._align(img, face)
            probs = self.classify(crop)
            idx = int(probs.argmax())
            label = MODEL_CLASSES[idx]
            meta = EMOTION_META[label]

            x, y, bw, bh = face["box"]
            x = max(0.0, x); y = max(0.0, y)
            bw = min(float(bw), w - x); bh = min(float(bh), h - y)

            results.append({
                "box": [round(x / scale, 1), round(y / scale, 1),
                        round(bw / scale, 1), round(bh / scale, 1)],
                "nbox": [round(x / w, 4), round(y / h, 4),
                         round(bw / w, 4), round(bh / h, 4)],
                # 头套贴合用的锚点，归一化到 0~1
                "anchors": {k: [round(v[0] / w, 5), round(v[1] / h, 5)]
                            for k, v in face["anchors"].items()},
                "pose": face["pose"],
                "det_score": face["det_score"],
                "emotion": label,
                "emotion_zh": meta["zh"],
                "emoji": meta["emoji"],
                "color": meta["color"],
                "desc": meta["desc"],
                "mask": MASK_FOR_EMOTION.get(label),
                "confidence": round(float(probs[idx]), 4),
                "probabilities": {MODEL_CLASSES[i]: round(float(p), 4)
                                  for i, p in enumerate(probs)},
            })

        results.sort(key=lambda r: r["confidence"], reverse=True)
        out: dict[str, Any] = {
            "face_count": len(results),
            "faces": results,
            "image_size": {"width": w, "height": h},
            "backend": self.backend,
            "infer_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if annotate:
            out["annotated"] = self._annotate(img, results, scale)
        return out

    # ------------------------------------------------------------------ #
    # 标注图
    # ------------------------------------------------------------------ #
    def _annotate(self, img: np.ndarray, results: list[dict], scale: float) -> str:
        """在图上画框 + 中文标签，返回 dataURL（PIL 绘制以保证中文正常显示）。"""
        try:
            from PIL import Image, ImageDraw
        except ImportError:  # 没装 pillow 时退回英文标签
            return self._annotate_cv2(img, results, scale)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).convert("RGB")
        draw = ImageDraw.Draw(pil)
        h, w = img.shape[:2]
        font_size = max(15, int(min(w, h) * 0.030))
        font = _load_font(font_size)
        stroke = max(2, int(min(w, h) * 0.0035))

        for r in results:
            x, y, bw, bh = [int(v * scale) for v in r["box"]]
            color = r["color"]
            draw.rectangle([x, y, x + bw, y + bh], outline=color, width=stroke)

            text = f'{r["emotion_zh"]} {r["confidence"] * 100:.0f}%'
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_x, pad_y = int(font_size * 0.55), int(font_size * 0.35)
            box_w, box_h = tw + pad_x * 2, th + pad_y * 2
            by = y - box_h - 4
            if by < 0:
                by = y + 4
            draw.rounded_rectangle([x, by, x + box_w, by + box_h],
                                   radius=int(font_size * 0.34), fill=color)
            draw.text((x + pad_x, by + pad_y - tb[1]), text,
                      font=font, fill=(255, 255, 255))

        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    def _annotate_cv2(self, img: np.ndarray, results: list[dict], scale: float) -> str:
        """无 pillow 时的英文标签兜底方案。"""
        canvas = img.copy()
        for r in results:
            x, y, bw, bh = [int(v * scale) for v in r["box"]]
            rgb = tuple(int(r["color"][i:i + 2], 16) for i in (1, 3, 5))
            color = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 3)
            text = f'{r["emotion"]} {r["confidence"] * 100:.0f}%'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
            ty = max(y - 10, th + 12)
            cv2.rectangle(canvas, (x, ty - th - 12), (x + tw + 16, ty + 4), color, -1)
            cv2.putText(canvas, text, (x + 8, ty - 6), cv2.FONT_HERSHEY_DUPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


# 全局单例（Flask 进程内复用，避免每请求重载模型）
_engine: EmotionEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> EmotionEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = EmotionEngine()
    return _engine
