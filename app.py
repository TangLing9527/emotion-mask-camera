"""
app.py
======
情绪识别 + 头套合成 Web 服务（Flask）

启动:  python app.py
然后浏览器打开:  http://127.0.0.1:5000

接口:
  GET  /                  页面
  GET  /api/health        模型状态
  GET  /api/masks         头套素材清单（锚点 / 尺寸）
  POST /api/analyze       上传图片 (multipart: image) -> 人脸 + 表情 + 锚点 + 标注图
  POST /api/analyze_frame 摄像头帧 (JSON: {image: dataURL}) -> 坐标 + 概率 + 锚点
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import webbrowser

from flask import Flask, jsonify, render_template, request, send_from_directory

from emotion_engine import EMOTION_META, LABELS_EN, get_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASK_DIR = os.path.join(BASE_DIR, "static", "masks")
MASK_MANIFEST = os.path.join(MASK_DIR, "masks.json")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 单张上限 16MB
app.config["JSON_AS_ASCII"] = False

_ready = threading.Event()
_boot_error: str | None = None
_masks: dict = {"items": {}}


def boot() -> None:
    """后台线程预热模型，避免首个请求卡住。"""
    global _boot_error, _masks
    try:
        t0 = time.perf_counter()
        engine = get_engine()
        print(f"[ok] 模型加载完成（{engine.backend}），用时 {time.perf_counter() - t0:.2f}s")
        if os.path.exists(MASK_MANIFEST):
            with open(MASK_MANIFEST, encoding="utf-8") as f:
                _masks = json.load(f)
            print(f"[ok] 头套素材 {len(_masks.get('items', {}))} 个")
        else:
            print("[warn] 没有 static/masks/masks.json，头套功能不可用")
        _ready.set()
    except Exception as exc:  # noqa: BLE001
        _boot_error = str(exc)
        print(f"[err] 模型加载失败: {exc}", file=sys.stderr)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "ready": _ready.is_set(),
        "error": _boot_error,
        "backend": get_engine().backend if _ready.is_set() else None,
        "labels": [{"key": k, **EMOTION_META[k]} for k in LABELS_EN],
        "masks": sorted(_masks.get("items", {}).keys()),
    })


@app.get("/api/masks")
def masks():
    if not _masks.get("items"):
        return jsonify({"error": "头套素材未生成，请运行 python tools/build_masks.py"}), 404
    return jsonify(_masks)


@app.get("/masks/<path:filename>")
def mask_file(filename: str):
    return send_from_directory(MASK_DIR, filename, max_age=86400)


@app.post("/api/analyze")
def analyze_upload():
    if not _ready.is_set():
        return jsonify({"error": "模型还在加载，请稍等几秒再试"}), 503

    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify({"error": "没有收到图片文件"}), 400

    try:
        img = get_engine().decode_image(file.read())
        result = get_engine().analyze(img, max_side=1280, annotate=True)
        result["filename"] = file.filename
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("analyze failed")
        return jsonify({"error": f"识别失败: {exc}"}), 500


@app.post("/api/analyze_frame")
def analyze_frame():
    """摄像头单帧识别：不返回标注图，由前端 canvas 自己画，省带宽。"""
    if not _ready.is_set():
        return jsonify({"error": "loading"}), 503

    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    if not data_url:
        return jsonify({"error": "缺少 image 字段"}), 400

    try:
        img = get_engine().decode_data_url(data_url)
        return jsonify(get_engine().analyze(img, max_side=640, annotate=False))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("frame failed")
        return jsonify({"error": str(exc)}), 500


def _open_browser(url: str, delay: float = 1.2) -> None:
    def _run() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_run, daemon=True).start()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    url = f"http://127.0.0.1:{port}"
    threading.Thread(target=boot, daemon=True).start()
    if "--no-browser" not in sys.argv:
        _open_browser(url)
    print("=" * 58)
    print("  🎭 情绪识别 + 头套系统已启动")
    print(f"  请在浏览器打开: {url}")
    print("  按 Ctrl+C 停止服务")
    print("=" * 58)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
