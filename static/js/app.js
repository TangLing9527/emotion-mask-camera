/* ============================================================
   塔菲透镜 · 前端逻辑
   后端只给「人脸框 + 两只眼睛等锚点 + 情绪概率」，
   真正的头套贴合（相似变换）在浏览器 canvas 里完成，
   所以实时预览是零延迟的，摄像头画面不会被服务端往返拖慢。
   ============================================================ */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const EMOTION_UI = {
    neutral:   { zh: "平静", color: "#94A3B8" },
    happiness: { zh: "开心", color: "#F5B33F" },
    surprise:  { zh: "惊讶", color: "#A78BFA" },
    sadness:   { zh: "难过", color: "#60A5FA" },
    anger:     { zh: "生气", color: "#F26D6D" },
    disgust:   { zh: "厌恶", color: "#A3C94E" },
    fear:      { zh: "害怕", color: "#C084FC" },
    contempt:  { zh: "轻蔑", color: "#2DD4BF" },
  };
  const ORDER = ["neutral", "happiness", "surprise", "sadness",
                 "anger", "disgust", "fear", "contempt"];

  const state = {
    mode: "photo",          // photo | camera
    live: false,
    inFlight: false,
    file: null,
    photo: null,            // 已加载的 ImageBitmap / Image
    labels: [],             // 后端元信息
    masks: {},              // manifest.items
    maskImgs: {},           // key -> HTMLImageElement
    masksReady: false,
    manualMask: null,       // 手动指定头套
    result: null,           // 最近一次分析结果
    activeFace: 0,
    displayed: [],          // 平滑后的人脸
    scaleMul: 1,
    dyMul: null,
    frames: 0,
    fps: 0,
    fpsAt: 0,
    tracks: new Map(),
    rafPending: false,
    lastFrame: null,        // 最近一帧的原始 blob，用于门控
  };

  const stage = $("stage");
  const video = $("video");
  const photoImg = $("photoImg");
  const overlay = $("overlay");
  const ctx = overlay.getContext("2d");
  const grab = document.createElement("canvas");
  const grabCtx = grab.getContext("2d");

  /* ---------------- 小工具 ---------------- */
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  function emoMeta(key) {
    return EMOTION_UI[key] || { zh: key, color: "#94A3B8" };
  }

  function showError(msg) {
    const box = $("errorBox");
    box.textContent = msg;
    box.hidden = false;
  }
  function clearError() { $("errorBox").hidden = true; }

  function setMeta(text) { $("resultMeta").textContent = text; }

  /* ---------------- 健康检查 + 素材 ---------------- */
  async function checkHealth() {
    const el = $("status");
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      if (d.ready) {
        el.dataset.state = "ready";
        $("statusText").textContent = d.backend === "mediapipe"
          ? "模型就绪 · 关键点已启用"
          : "模型就绪 · 基础模式";
        state.labels = d.labels || [];
        await loadMasks();
      } else if (d.error) {
        el.dataset.state = "error";
        $("statusText").textContent = "模型加载失败";
        showError(d.error);
      } else {
        setTimeout(checkHealth, 900);
      }
    } catch (e) {
      el.dataset.state = "error";
      $("statusText").textContent = "服务未连接";
      showError("连不上后端服务，请确认 python app.py 还在运行。");
    }
  }

  async function loadMasks() {
    try {
      const r = await fetch("/api/masks");
      if (!r.ok) throw new Error("no masks");
      const d = await r.json();
      state.masks = d.items || {};
      const keys = Object.keys(state.masks);
      await Promise.all(keys.map((k) => new Promise((res) => {
        const im = new Image();
        im.onload = () => { state.maskImgs[k] = im; res(); };
        im.onerror = () => res();
        im.src = "/masks/" + state.masks[k].file;
      })));
      state.masksReady = keys.length > 0;
      renderMaskGrid();
    } catch (e) {
      state.masksReady = false;
      $("maskHint").textContent = "素材缺失";
    }
  }

  /* ---------------- 相似变换 ----------------
     两组对应点求「尺度 + 旋转 + 平移」，返回 canvas 的 6 参数矩阵。 */
  function similarity(src, dst) {
    const n = src.length;
    let sx = 0, sy = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      sx += src[i][0]; sy += src[i][1];
      dx += dst[i][0]; dy += dst[i][1];
    }
    sx /= n; sy /= n; dx /= n; dy /= n;
    let dot = 0, cross = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const px = src[i][0] - sx, py = src[i][1] - sy;
      const qx = dst[i][0] - dx, qy = dst[i][1] - dy;
      dot += px * qx + py * qy;
      cross += px * qy - py * qx;
      den += px * px + py * py;
    }
    const theta = Math.atan2(cross, dot);
    const scale = den > 1e-6 ? Math.hypot(dot, cross) / den : 1;
    const ca = Math.cos(theta) * scale;
    const sa = Math.sin(theta) * scale;
    return [ca, sa, -sa, ca,
            dx - (ca * sx - sa * sy),
            dy - (sa * sx + ca * sy)];
  }

  /** 头套 → 画面 的变换矩阵；head 是已平滑的人脸数据 */
  function maskMatrix(key, head, W, H) {
    const item = state.masks[key];
    const img = state.maskImgs[key];
    if (!item || !img) return null;

    const mw = img.naturalWidth, mh = img.naturalHeight;
    const a = item.anchor.eye_a, b = item.anchor.eye_b;
    const A = head.anchors.eye_a, B = head.anchors.eye_b;
    const paX = A[0] * W, paY = A[1] * H;
    const pbX = B[0] * W, pbY = B[1] * H;

    const midX = (paX + pbX) / 2, midY = (paY + pbY) / 2;
    const inter = Math.hypot(pbX - paX, pbY - paY) || 1;
    const s = item.scale * state.scaleMul;
    const dy = inter * (state.dyMul === null ? item.dy : state.dyMul);

    const dst = [
      [midX + (paX - midX) * s, midY + (paY - midY) * s + dy],
      [midX + (pbX - midX) * s, midY + (pbY - midY) * s + dy],
    ];
    return similarity([[a[0] * mw, a[1] * mh], [b[0] * mw, b[1] * mh]], dst);
  }

  /* ---------------- 绘制 ---------------- */
  function drawStage() {
    const W = overlay.width, H = overlay.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!W || !H) return;

    const mirror = state.mode === "camera";
    const faces = state.displayed;
    const showMask = $("maskToggle").checked && state.masksReady;
    const showBox = $("boxToggle").checked;

    ctx.save();
    if (mirror) { ctx.translate(W, 0); ctx.scale(-1, 1); }

    // 头套（先画远的，避免近处被盖）
    if (showMask) {
      const sorted = [...faces].sort((p, q) => (q.anchors.eye_a[1] || 0) - (p.anchors.eye_a[1] || 0));
      for (const f of sorted) {
        const key = state.manualMask || f.emotion;
        const img = state.maskImgs[key];
        const m = maskMatrix(key, f, W, H);
        if (!m || !img) continue;
        ctx.save();
        ctx.transform(m[0], m[1], m[2], m[3], m[4], m[5]);
        ctx.drawImage(img, 0, 0, img.naturalWidth, img.naturalHeight);
        ctx.restore();
      }
    }

    // 检测框
    if (showBox) {
      for (const f of faces) {
        const [nx, ny, nw, nh] = f.nbox;
        const x = nx * W, y = ny * H, w = nw * W, h = nh * H;
        const c = emoMeta(f.emotion).color;
        ctx.lineWidth = Math.max(1.5, W / 420);
        ctx.strokeStyle = c;
        ctx.globalAlpha = 0.85;
        ctx.strokeRect(x, y, w, h);
        ctx.globalAlpha = 1;

        const label = `${emoMeta(f.emotion).zh} ${Math.round(f.confidence * 100)}%`;
        const fs = Math.max(11, W / 44);
        ctx.font = `600 ${fs}px "PingFang SC", "Microsoft YaHei", sans-serif`;
        const tw = ctx.measureText(label).width;
        const bh = fs * 1.75;
        let by = y - bh - 5;
        if (by < 2) by = y + 5;
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.roundRect(x, by, tw + fs * 1.1, bh, 5);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.textBaseline = "middle";
        ctx.fillText(label, x + fs * 0.55, by + bh / 2 + 1);
      }
    }
    ctx.restore();
  }

  /* ---------------- 时间平滑 + 情绪迟滞 ---------------- */
  function trackFaces(faces, now) {
    const out = [];
    const alphaP = 0.45, alphaA = 0.55;

    faces.forEach((f, i) => {
      let tr = state.tracks.get(i);
      if (!tr) {
        tr = {
          anchors: JSON.parse(JSON.stringify(f.anchors)),
          probs: { ...f.probabilities },
          emotion: f.emotion,
          changedAt: now,
          cand: null,
          candN: 0,
        };
        state.tracks.set(i, tr);
      } else {
        for (const k of ["eye_a", "eye_b", "mouth", "chin", "top"]) {
          const prev = tr.anchors[k] || f.anchors[k];
          const cur = f.anchors[k];
          tr.anchors[k] = [
            prev[0] + (cur[0] - prev[0]) * alphaA,
            prev[1] + (cur[1] - prev[1]) * alphaA,
          ];
        }
        let sum = 0;
        const p = {};
        for (const k in f.probabilities) {
          const v = (tr.probs[k] ?? 0) * (1 - alphaP) + f.probabilities[k] * alphaP;
          p[k] = v; sum += v;
        }
        for (const k in p) p[k] /= sum || 1;
        tr.probs = p;
      }

      // 迟滞：新情绪要连续两帧领先才切换，且至少保持 260ms
      let top = tr.emotion, best = -1;
      for (const k in tr.probs) if (tr.probs[k] > best) { best = tr.probs[k]; top = k; }
      if (top !== tr.emotion) {
        if (top === tr.cand) tr.candN += 1;
        else { tr.cand = top; tr.candN = 1; }
        const lead = best - (tr.probs[tr.emotion] ?? 0);
        if (tr.candN >= 2 && lead > 0.06 && now - tr.changedAt > 260) {
          tr.emotion = top;
          tr.changedAt = now;
          tr.candN = 0;
          tr.cand = null;
        }
      } else {
        tr.cand = null; tr.candN = 0;
      }

      out.push({
        ...f,
        anchors: tr.anchors,
        probabilities: tr.probs,
        emotion: tr.emotion,
        confidence: tr.probs[tr.emotion] ?? f.confidence,
      });
    });

    for (const k of [...state.tracks.keys()]) {
      if (k >= faces.length) state.tracks.delete(k);
    }
    return out;
  }

  /* ---------------- 结果面板 ---------------- */
  function renderResult(res, source) {
    state.result = res;
    const body = $("insBody");
    const empty = $("insEmpty");

    if (!res.face_count) {
      body.hidden = true;
      empty.hidden = false;
      state.displayed = [];
      if (window.TaffyCloud) window.TaffyCloud.setContext(null, source);
      $("insEmptyText").textContent = source === "camera"
        ? "画面里还没看到正脸，正对着镜头试试"
        : "这张图里没识别到人脸，换一张正脸照试试";
      setMeta(`未检出 · ${res.infer_ms}ms`);
      drawStage();
      return;
    }

    empty.hidden = true;
    body.hidden = false;

    const faces = res.faces;
    const idx = clamp(state.activeFace, 0, faces.length - 1);
    state.activeFace = idx;
    const f = faces[idx];
    const meta = emoMeta(f.emotion);
    const pct = Math.round(f.confidence * 100);

    const hero = $("hero");
    hero.style.setProperty("--c", meta.color);
    $("heroLabel").textContent = meta.zh;
    $("heroPct").textContent = pct;
    $("heroFill").style.width = pct + "%";
    $("heroDesc").textContent = f.desc || "";
    $("heroBackend").textContent = res.backend === "mediapipe" ? "478 landmarks" : "5 points";
    const pose = f.pose || {};
    const yaw = Math.round(pose.yaw || 0);
    const pitch = Math.round(pose.pitch || 0);
    const roll = Math.round(pose.roll || 0);
    $("heroPose").textContent = `yaw ${yaw}° · pitch ${pitch}°`;
    $("poseYaw").textContent = yaw + "°";
    $("posePitch").textContent = pitch + "°";
    $("poseRoll").textContent = roll + "°";
    const R = 26;   // 圆盘半径（像素）
    $("poseDot").style.transform =
      `translate(${(yaw / 45) * R}px, ${(pitch / 45) * R}px)`;
    const absMax = Math.max(Math.abs(yaw), Math.abs(pitch));
    $("poseHint").textContent = absMax < 8 ? "正面" : absMax < 25 ? "微侧" : "大角度侧脸";

    // 多人脸切换
    const row = $("faceRow");
    if (faces.length > 1) {
      row.hidden = false;
      if (row.childElementCount !== faces.length) {
        row.innerHTML = "";
        faces.forEach((face, i) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "face-pill";
          b.addEventListener("click", () => {
            state.activeFace = i;
            renderResult(state.result, source);
          });
          row.appendChild(b);
        });
      }
      Array.from(row.children).forEach((b, i) => {
        const face = faces[i];
        const txt = `#${i + 1} ${emoMeta(face.emotion).zh} ${Math.round(face.confidence * 100)}%`;
        if (b.textContent !== txt) b.textContent = txt;
        b.classList.toggle("is-on", i === idx);
      });
    } else {
      row.hidden = true;
      if (row.childElementCount) row.innerHTML = "";
    }

    // 分布条
    const bars = $("bars");
    if (!bars.childElementCount) {
      ORDER.forEach((key) => {
        const row2 = document.createElement("div");
        row2.className = "bar";
        row2.dataset.k = key;
        row2.innerHTML =
          `<span class="bar-name">${emoMeta(key).zh}</span>` +
          `<span class="bar-track"><span class="bar-fill"></span></span>` +
          `<span class="bar-val">0%</span>`;
        bars.appendChild(row2);
      });
    }
    ORDER.forEach((key) => {
      const row2 = bars.querySelector(`[data-k="${key}"]`);
      if (!row2) return;
      const p = f.probabilities[key] ?? 0;
      row2.classList.toggle("is-top", key === f.emotion);
      const fill = row2.querySelector(".bar-fill");
      fill.style.setProperty("--c", emoMeta(key).color);
      fill.style.width = Math.max(p * 100, 1.2) + "%";
      row2.querySelector(".bar-val").textContent = Math.round(p * 100) + "%";
    });

    // 统计
    $("stats").innerHTML =
      stat("检测分", Math.round((f.det_score ?? 0) * 100) + "%") +
      stat("单帧耗时", res.infer_ms + " ms") +
      stat("人脸数", String(res.face_count));

    setMeta(source === "camera" ? "实时" : new Date().toLocaleTimeString("zh-CN"));
    syncMaskActive();

    // 交给云端模块：记录当前这张脸，供「塔菲点评」使用
    if (window.TaffyCloud) {
      window.TaffyCloud.setContext({ ...f, faceCount: res.face_count }, source);
    }
  }

  function stat(k, v) {
    return `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  }

  /* ---------------- 头套列表 ---------------- */
  function renderMaskGrid() {
    const grid = $("maskGrid");
    grid.innerHTML = "";
    ORDER.forEach((key) => {
      const item = state.masks[key];
      if (!item) return;
      const cell = document.createElement("button");
      cell.type = "button";
      cell.className = "mask-cell";
      cell.dataset.k = key;
      cell.title = `${emoMeta(key).zh} · 点击固定成这张头套`;
      cell.innerHTML =
        `<img src="/masks/${item.file}" alt="${emoMeta(key).zh}" loading="lazy">` +
        `<span>${emoMeta(key).zh}</span>`;
      cell.addEventListener("click", () => {
        state.manualMask = state.manualMask === key ? null : key;
        $("maskHint").textContent = state.manualMask ? "已固定" : "跟随情绪";
        syncMaskActive();
        drawStage();
      });
      grid.appendChild(cell);
    });
    syncMaskActive();
  }

  function syncMaskActive() {
    const target = state.manualMask || (state.displayed[state.activeFace]?.emotion);
    document.querySelectorAll(".mask-cell").forEach((c) => {
      c.classList.toggle("is-on", c.dataset.k === target);
    });
  }

  /* ---------------- 照片模式 ---------------- */
  const dropzone = $("dropzone");
  const fileInput = $("fileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault(); dropzone.classList.add("dragging");
    }));
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, () => dropzone.classList.remove("dragging")));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) loadPhoto(f);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) loadPhoto(fileInput.files[0]);
    fileInput.value = "";
  });

  function loadPhoto(file) {
    if (!file.type.startsWith("image/")) {
      showError("请选择图片文件（JPG / PNG / WEBP）");
      return;
    }
    clearError();
    state.file = file;
    state.tracks.clear();
    state.displayed = [];
    state.activeFace = 0;

    const url = URL.createObjectURL(file);
    photoImg.onload = () => {
      $("stageBg").style.backgroundImage = `url("${url}")`;
      stage.dataset.has = "1";
      $("btnReset").hidden = false;
      $("btnDownload").hidden = true;
      setMeta("识别中");
      overlay.width = photoImg.naturalWidth;
      overlay.height = photoImg.naturalHeight;
      analyzePhoto();
    };
    photoImg.src = url;
  }

  async function analyzePhoto() {
    if (!state.file || state.mode !== "photo") return;
    stage.dataset.busy = "1";
    clearError();
    try {
      const fd = new FormData();
      fd.append("image", state.file);
      const r = await fetch("/api/analyze", { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok || d.error) throw new Error(d.error || "识别失败");

      state.displayed = d.faces || [];
      state.tracks.clear();
      d.faces.forEach((f, i) => {
        state.tracks.set(i, {
          anchors: JSON.parse(JSON.stringify(f.anchors)),
          probs: { ...f.probabilities },
          emotion: f.emotion, changedAt: 0, cand: null, candN: 0,
        });
      });

      if (d.image_size) {
        overlay.width = d.image_size.width;
        overlay.height = d.image_size.height;
      }
      renderResult(d, "photo");
      drawStage();
      $("btnDownload").hidden = !d.face_count;
      $("btnDownload").dataset.stamp = Date.now();

      // 写入云端情绪档案（只上传数值，不含图片）
      if (window.TaffyCloud && d.face_count && d.faces[0]) {
        window.TaffyCloud.record(d.faces[0], {
          source: "photo",
          faceCount: d.face_count,
          maskKey: state.manualMask || d.faces[0].emotion,
        });
      }
    } catch (e) {
      showError(e.message || "识别失败，请重试");
      setMeta("失败");
    } finally {
      stage.dataset.busy = "0";
    }
  }

  $("btnReset").addEventListener("click", () => {
    state.file = null;
    state.photo = null;
    state.result = null;
    state.displayed = [];
    state.tracks.clear();
    stage.dataset.has = "0";
    photoImg.removeAttribute("src");
    overlay.width = 1; overlay.height = 1;
    $("btnReset").hidden = true;
    $("btnDownload").hidden = true;
    $("insBody").hidden = true;
    $("insEmpty").hidden = false;
    $("insEmptyText").textContent = "上传一张照片，或者打开摄像头";
    setMeta("等待输入");
    clearError();
    drawStage();
  });

  /* ---------------- 摄像头模式 ---------------- */
  $("btnCamStart").addEventListener("click", startCamera);
  $("btnCamStop").addEventListener("click", stopCamera);

  async function startCamera() {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("当前浏览器不支持摄像头。请用 Chrome / Edge 打开 http://127.0.0.1:5000");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();

      const vw = video.videoWidth || 1280;
      const vh = video.videoHeight || 720;
      overlay.width = vw;
      overlay.height = vh;

      stage.dataset.live = "1";
      stage.dataset.hud = "1";
      $("btnCamStart").hidden = true;
      $("btnCamStop").hidden = false;
      $("btnSnap").hidden = false;

      state.live = true;
      state.frames = 0;
      state.fpsAt = performance.now();
      state.tracks.clear();
      loop();
    } catch (e) {
      const name = e && e.name;
      let msg = "无法打开摄像头：" + (e.message || name);
      if (name === "NotAllowedError") msg = "摄像头权限被拒绝。点地址栏左侧的图标允许摄像头后重试。";
      else if (name === "NotFoundError") msg = "没有找到可用的摄像头。";
      else if (name === "NotReadableError") msg = "摄像头被别的程序占用了（比如会议软件），关掉再试。";
      showError(msg);
    }
  }

  function stopCamera() {
    state.live = false;
    state.inFlight = false;
    if (video.srcObject) {
      video.srcObject.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
    }
    stage.dataset.live = "0";
    stage.dataset.hud = "0";
    $("btnCamStart").hidden = false;
    $("btnCamStop").hidden = true;
    $("btnSnap").hidden = true;
    state.displayed = [];
    state.tracks.clear();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    $("insBody").hidden = true;
    $("insEmpty").hidden = false;
    setMeta("等待输入");
  }

  async function loop() {
    if (!state.live) return;
    if (state.inFlight) { setTimeout(loop, 50); return; }
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) { setTimeout(loop, 120); return; }

    const W = 512;
    const H = Math.round((vh / vw) * W);
    grab.width = W; grab.height = H;
    grabCtx.drawImage(video, 0, 0, W, H);
    const dataUrl = grab.toDataURL("image/jpeg", 0.6);

    state.inFlight = true;
    const t0 = performance.now();
    try {
      const r = await fetch("/api/analyze_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      const d = await r.json();
      if (d.error) throw new Error(d.error);

      const latency = Math.round(performance.now() - t0);
      const faces = (d.faces || []).sort((a, b) => a.nbox[0] - b.nbox[0]);
      const smoothed = trackFaces(faces, performance.now());
      state.displayed = smoothed;

      if (smoothed.length) {
        const sorted = [...smoothed].sort((a, b) => b.confidence - a.confidence);
        state.activeFace = smoothed.indexOf(sorted[0]);
        renderResult({ ...d, faces: smoothed, face_count: smoothed.length }, "camera");
      } else {
        state.activeFace = 0;
        renderResult({ ...d, faces: [], face_count: 0 }, "camera");
      }
      drawStage();
      updateHud(smoothed.length, latency);
    } catch (e) {
      /* 单帧失败不打断循环 */
    } finally {
      state.inFlight = false;
      setTimeout(loop, 40);
    }
  }

  function updateHud(count, latency) {
    state.frames++;
    const now = performance.now();
    if (now - state.fpsAt >= 900) {
      state.fps = Math.round((state.frames * 1000) / (now - state.fpsAt));
      state.frames = 0;
      state.fpsAt = now;
      $("chipFps").textContent = state.fps + " FPS";
    }
    $("chipLatency").textContent = latency + " ms";
    $("chipFaces").textContent = count + " 张脸";
  }

  /* ---------------- 拍照 / 下载 ---------------- */
  $("btnSnap").addEventListener("click", () => {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) return;
    const c = document.createElement("canvas");
    c.width = vw; c.height = vh;
    const cx = c.getContext("2d");
    cx.save();
    cx.translate(vw, 0); cx.scale(-1, 1);      // 和预览一致的镜像
    cx.drawImage(video, 0, 0, vw, vh);
    paintMasks(cx, vw, vh, state.displayed, true);
    cx.restore();

    // 拍一张也算一次识别，记进云端
    if (window.TaffyCloud && state.displayed.length) {
      const f = state.displayed[state.activeFace] || state.displayed[0];
      window.TaffyCloud.record(f, {
        source: "camera",
        faceCount: state.displayed.length,
        maskKey: state.manualMask || f.emotion,
      });
    }

    const a = document.createElement("a");
    a.download = `taffy-mask-${Date.now()}.png`;
    a.href = c.toDataURL("image/png");
    a.click();
  });

  $("btnDownload").addEventListener("click", () => {
    if (!state.file) return;
    const natW = photoImg.naturalWidth, natH = photoImg.naturalHeight;
    const c = document.createElement("canvas");
    c.width = natW; c.height = natH;
    const cx = c.getContext("2d");
    cx.drawImage(photoImg, 0, 0, natW, natH);
    paintMasks(cx, natW, natH, state.displayed, true);
    const a = document.createElement("a");
    a.download = `taffy-mask-${Date.now()}.png`;
    a.href = c.toDataURL("image/png");
    a.click();
  });

  /** 在任意尺寸的画布上画头套（导出时用，不受屏幕缩放影响） */
  function paintMasks(cx, W, H, faces, withMask) {
    if (!withMask || !$("maskToggle").checked) return;
    for (const f of faces) {
      const key = state.manualMask || f.emotion;
      const img = state.maskImgs[key];
      const m = maskMatrix(key, f, W, H);
      if (!m || !img) continue;
      cx.save();
      cx.transform(m[0], m[1], m[2], m[3], m[4], m[5]);
      cx.drawImage(img, 0, 0, img.naturalWidth, img.naturalHeight);
      cx.restore();
    }
  }

  /* ---------------- 模式切换 ---------------- */
  function switchMode(mode) {
    if (mode === state.mode) return;
    state.mode = mode;
    state.tracks.clear();
    state.displayed = [];
    document.querySelectorAll(".seg-btn").forEach((b) =>
      b.classList.toggle("is-on", b.dataset.mode === mode));
    stage.dataset.mode = mode;

    if (mode === "photo") {
      stopCamera();
      $("btnCamStart").hidden = true;
      $("btnDownload").hidden = !(state.result && state.result.face_count);
      if (state.file) {
        stage.dataset.has = "1";
        $("btnReset").hidden = false;
        // 从摄像头切回来时画布尺寸被重置过，按原图恢复
        if (photoImg.naturalWidth) {
          overlay.width = photoImg.naturalWidth;
          overlay.height = photoImg.naturalHeight;
        }
        state.displayed = (state.result && state.result.faces) || [];
        if (state.result) renderResult(state.result, "photo");
        drawStage();
      } else {
        stage.dataset.has = "0";
        $("btnReset").hidden = true;
        $("insBody").hidden = true;
        $("insEmpty").hidden = false;
        $("insEmptyText").textContent = "上传一张照片，或者打开摄像头";
      }
    } else {
      stage.dataset.has = "0";
      $("btnCamStart").hidden = false;
      $("btnReset").hidden = true;
      $("btnDownload").hidden = true;
      $("insBody").hidden = true;
      $("insEmpty").hidden = false;
      $("insEmptyText").textContent = "点「开启摄像头」，头套会跟着你的脸走";
      setMeta("等待输入");
      overlay.width = 1; overlay.height = 1;
    }
    try { history.replaceState(null, "", mode === "camera" ? "#camera" : "#"); } catch (e) {}
  }

  document.querySelectorAll(".seg-btn").forEach((b) =>
    b.addEventListener("click", () => switchMode(b.dataset.mode)));

  /* ---------------- 微调 ---------------- */
  $("btnTune").addEventListener("click", () => {
    const p = $("tunePanel");
    p.hidden = !p.hidden;
    $("btnTune").classList.toggle("is-on", !p.hidden);
  });
  $("rngScale").addEventListener("input", (e) => {
    state.scaleMul = parseFloat(e.target.value);
    $("outScale").textContent = state.scaleMul.toFixed(2) + "×";
    drawStage();
  });
  $("rngDy").addEventListener("input", (e) => {
    state.dyMul = parseFloat(e.target.value);
    $("outDy").textContent = state.dyMul.toFixed(2);
    drawStage();
  });
  $("btnTuneReset").addEventListener("click", () => {
    state.scaleMul = 1;
    state.dyMul = null;
    $("rngScale").value = 1;
    $("outScale").textContent = "1.00×";
    $("rngDy").value = 0.5;
    $("outDy").textContent = "0.50";
    drawStage();
  });

  $("maskToggle").addEventListener("change", drawStage);
  $("boxToggle").addEventListener("change", () => {
    if (state.result && state.result.faces) drawStage();
  });

  /* ---------------- 说明弹层 ---------------- */
  $("btnHelp").addEventListener("click", () => { $("helpSheet").hidden = false; });
  $("btnCloseHelp").addEventListener("click", () => { $("helpSheet").hidden = true; });
  $("helpSheet").addEventListener("click", (e) => {
    if (e.target === $("helpSheet")) $("helpSheet").hidden = true;
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("helpSheet").hidden = true;
  });

  /* ---------------- 启动 ---------------- */
  checkHealth();
  if (location.hash === "#camera") switchMode("camera");
  window.addEventListener("hashchange", () =>
    switchMode(location.hash === "#camera" ? "camera" : "photo"));
  window.addEventListener("beforeunload", stopCamera);
})();
