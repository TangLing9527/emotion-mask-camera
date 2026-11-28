/* ============================================================
   塔菲透镜 · 云端模块
   ------------------------------------------------------------
   负责三件事：
     1. 把每次识别的「情绪数值」写进云数据库（照片一次、拍照一次）
     2. 读出全站匿名统计与最近记录
     3. 调用云端的 AI 模型，对当前这张脸生成两句点评

   隐私边界：上云的只有情绪标签、概率、姿态角、人脸数，
   没有照片、没有人脸特征、没有任何身份信息。

   SDK 通过 index.html 里的 <script> 引入，挂成全局 WorkBuddyCloud。
   ============================================================ */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  /* publicConfig 由 workbuddy_cloud_service 返回，原样透传即可。
     publishableKey 只标识「哪个应用」，本身不带权限，服务端还会校验来源域名。 */
  const PUBLIC_CONFIG = {
    endpoint: "https://emotion-mask-camera.app.workbuddy.host",
    oauthRelayBaseUrl: "https://www.workbuddy.cn/v2/as/genie-baas/oauth",
    publishableKey: "wbpk_BwZK6MCddJwZkHztFbg3aO_jfZeTbZbhjg8rXgSD1f9hHK8EcyIuerI",
  };

  const TABLE = "emotion_records";
  const FEED_LIMIT = 8;
  const AI_MIN_GAP = 3000;      // 两次点评之间的最小间隔，防止连点把额度刷完

  const EMOTION_ZH = {
    neutral: "平静", happiness: "开心", surprise: "惊讶", sadness: "难过",
    anger: "生气", disgust: "厌恶", fear: "害怕", contempt: "轻蔑",
  };

  const C = {
    client: null,
    ready: false,
    reason: "",          // 不可用原因（给用户看）
    models: null,
    context: null,       // { face, source } 当前用于点评的脸
    stats: null,
    feed: [],
    aiBusy: false,
    aiText: "",
    aiCtrl: null,
    lastAiAt: 0,
    lastError: "",
    lastSig: "",
    lastSigAt: 0,
    closeTimer: 0,
    toastedOnce: false,
  };

  /* ---------------- 小工具 ---------------- */

  function isLocalHost() {
    const h = location.hostname;
    if (h === "localhost" || h === "127.0.0.1" || h === "::1" || h === "") return true;
    if (/^10\./.test(h)) return true;
    if (/^192\.168\./.test(h)) return true;
    if (/^172\.(1[6-9]|2\d|3[01])\./.test(h)) return true;
    return false;
  }

  function toast(msg) {
    let el = document.querySelector(".cloud-toast");
    if (!el) {
      el = document.createElement("div");
      el.className = "cloud-toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add("is-on");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("is-on"), 4200);
  }

  function clockText(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "--:--";
    const now = new Date();
    const sameDay = d.toDateString() === now.toDateString();
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    if (sameDay) return `${hh}:${mm}`;
    return `${d.getMonth() + 1}/${d.getDate()} ${hh}:${mm}`;
  }

  function errText(error) {
    if (!error) return "未知错误";
    const raw = String(error.code || error.error?.code || "");
    const code = raw.toUpperCase();
    if (code.includes("42P01")) return "云端数据表还未创建";
    if (code.includes("42501")) return "云端拒绝了这次操作（权限策略）";
    if (code.includes("23514")) return "数据不满足云端字段约束";
    if (code.startsWith("AUTH") || code.includes("UNAUTHENTICATED")) {
      return "云端仅支持在正式网址使用";
    }
    if (code.startsWith("QUOTA") || code.includes("RATE_LIMIT")) {
      return "云端额度不足或请求过快，请稍后再试";
    }
    if (code.startsWith("GATEWAY") || code.startsWith("MODEL")) {
      return "模型服务暂时不可用，请稍后再试";
    }
    return error.message || error.error?.message || "云端请求失败";
  }

  /* ---------------- 初始化 ---------------- */

  function init() {
    if (!window.WorkBuddyCloud || !window.WorkBuddyCloud.createWorkBuddyCloud) {
      C.reason = "云 SDK 未加载";
      paintStatus();
      return;
    }
    if (isLocalHost()) {
      // 云端按来源域名校验，本地地址调不通；直接说明原因，避免无谓报错
      C.reason = "云端功能请在正式网址使用";
      paintStatus();
      return;
    }
    try {
      C.client = window.WorkBuddyCloud.createWorkBuddyCloud({
        endpoint: PUBLIC_CONFIG.endpoint,
        oauthRelayBaseUrl: PUBLIC_CONFIG.oauthRelayBaseUrl,
        publishableKey: PUBLIC_CONFIG.publishableKey,
      });
      C.ready = true;
      paintStatus();
    } catch (e) {
      C.reason = "云服务初始化失败：" + (e.message || e);
      paintStatus();
    }
  }

  /* ---------------- 写入记录 ---------------- */

  /**
   * @param {object} face  单张脸的结果（emotion / confidence / probabilities / pose）
   * @param {object} meta  { source, faceCount, maskKey }
   */
  async function record(face, meta) {
    if (!C.ready || !face || !face.emotion) return;
    // 同一结果短期内重复上报就去重（例如重绘触发两次）
    const sig = `${face.emotion}|${Math.round((face.confidence || 0) * 1000)}`;
    if (sig === C.lastSig && Date.now() - C.lastSigAt < 1500) return;
    C.lastSig = sig;
    C.lastSigAt = Date.now();
    const row = {
      emotion: face.emotion,
      confidence: Math.round((face.confidence || 0) * 10000) / 10000,
      probabilities: face.probabilities || {},
      pose: face.pose || null,
      face_count: Math.max(1, Math.min(20, meta.faceCount || 1)),
      source: meta.source === "camera" ? "camera" : "photo",
      mask_key: meta.maskKey || face.emotion,
    };
    try {
      const { error } = await C.client.database.from(TABLE).insert(row);
      if (error) throw error;
      bumpBadge();
      if ($("cloudSheet").hidden === false) refresh(true);
    } catch (e) {
      C.lastError = errText(e);
      paintStatus();
      if (!C.toastedOnce) {
        C.toastedOnce = true;
        toast("云端记录没存上：" + C.lastError);
      }
    }
  }

  function bumpBadge() {
    const dot = $("cloudDot");
    if (!dot) return;
    dot.classList.add("is-live");
    dot.classList.remove("is-bad");
  }

  /* ---------------- 读取统计 ---------------- */

  async function countRows(sinceIso) {
    let q = C.client.database.from(TABLE).select("*", { count: "exact", head: true });
    if (sinceIso) q = q.gte("created_at", sinceIso);
    const { count, error } = await q;
    if (error) throw error;
    return count || 0;
  }

  function startOfToday() {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d.toISOString();
  }

  async function refresh(silent) {
    if (!C.ready) {
      paintStatus();
      paintUnavailable();
      if (!silent) toast(C.reason || "云端暂不可用");
      return;
    }
    setFoot("读取中…");
    try {
      const [total, today, dist, recent] = await Promise.all([
        countRows(null),
        countRows(startOfToday()),
        C.client.database.rpc("emotion_stats"),
        C.client.database.from(TABLE)
          .select("emotion, confidence, source, created_at")
          .order("created_at", { ascending: false })
          .limit(60),
      ]);
      if (dist.error) throw dist.error;
      if (recent.error) throw recent.error;

      C.stats = {
        total,
        today,
        dist: (dist.data || []).map((r) => ({
          emotion: r.emotion,
          total: Number(r.total) || 0,
        })),
        recent: recent.data || [],
      };
      C.lastError = "";
      renderStats();
      setFoot(`已连接 · 全站 ${total} 条`);
      paintStatus();
    } catch (e) {
      C.lastError = errText(e);
      setFoot("读取失败：" + C.lastError);
      paintStatus();
      if (!silent) toast(C.lastError);
    }
  }

  /* ---------------- 渲染 ---------------- */

  function paintStatus() {
    const dot = $("cloudDot");
    const foot = $("cloudStatus");
    if (dot) {
      dot.classList.toggle("is-bad", !C.ready || !!C.lastError);
      dot.classList.toggle("is-live", C.ready && !C.lastError);
      dot.title = C.ready && !C.lastError ? "云端已连接" : C.reason || C.lastError || "云端未连接";
    }
    if (foot) {
      if (!C.ready) foot.textContent = C.reason || "云端未连接";
      else if (C.lastError) foot.textContent = C.lastError;
    }
  }

  function setFoot(text) {
    const el = $("cloudStatus");
    if (el) el.textContent = text;
  }

  function paintUnavailable() {
    const why = C.reason || C.lastError || "云端未连接";
    $("csTotal").textContent = "—";
    $("csToday").textContent = "—";
    $("csTop").textContent = "—";
    $("csWindow").textContent = "未连接";

    const bars = $("cloudBars");
    bars.innerHTML = "";
    const p = document.createElement("p");
    p.className = "cloud-empty";
    p.textContent = `${why}。正式发布后这里会显示全站情绪占比。`;
    bars.appendChild(p);

    const feed = $("cloudFeed");
    feed.innerHTML = "";
    const li = document.createElement("li");
    li.className = "cloud-empty";
    li.textContent = why;
    feed.appendChild(li);
  }

  function renderStats() {
    const s = C.stats;
    if (!s) return;
    $("csTotal").textContent = String(s.total);
    $("csToday").textContent = String(s.today);

    const top = s.dist[0];
    $("csTop").textContent = top ? EMOTION_ZH[top.emotion] || top.emotion : "—";
    $("csWindow").textContent = s.total ? `全站 ${s.total} 条` : "还没有数据";

    // 占比条
    const box = $("cloudBars");
    box.innerHTML = "";
    const sum = s.dist.reduce((a, b) => a + b.total, 0) || 1;
    const rows = s.dist.slice(0, 5);
    if (!rows.length) {
      const p = document.createElement("p");
      p.className = "cloud-empty";
      p.textContent = "还没有任何记录，识别一次就会出现在这里。";
      box.appendChild(p);
    }
    rows.forEach((r) => {
      const pct = Math.round((r.total / sum) * 100);
      const row = document.createElement("div");
      row.className = "cloud-bar";
      row.innerHTML =
        `<span class="cb-name">${EMOTION_ZH[r.emotion] || r.emotion}</span>` +
        `<span class="cb-track"><span class="cb-fill"></span></span>` +
        `<span class="cb-val">${pct}%</span>`;
      const fill = row.querySelector(".cb-fill");
      fill.style.width = Math.max(pct, 1.5) + "%";
      fill.dataset.k = r.emotion;
      box.appendChild(row);
    });

    // 最近记录
    const feed = $("cloudFeed");
    feed.innerHTML = "";
    const items = s.recent.slice(0, FEED_LIMIT);
    if (!items.length) {
      const li = document.createElement("li");
      li.className = "cloud-empty";
      li.textContent = "暂无记录";
      feed.appendChild(li);
    }
    items.forEach((it) => {
      const li = document.createElement("li");
      const name = EMOTION_ZH[it.emotion] || it.emotion;
      const pct = Math.round((Number(it.confidence) || 0) * 100);
      li.innerHTML =
        `<span class="cf-dot" data-k="${it.emotion}"></span>` +
        `<span class="cf-name">${name}</span>` +
        `<span class="cf-pct">${pct}%</span>` +
        `<span class="cf-src">${it.source === "camera" ? "实时" : "照片"}</span>` +
        `<span class="cf-time">${clockText(it.created_at)}</span>`;
      feed.appendChild(li);
    });
  }

  /* ---------------- AI 点评 ---------------- */

  async function pickModel() {
    if (C.models && C.models.length) return C.models[0];
    const res = await C.client.llm.models.list();
    const list = Array.isArray(res) ? res : res?.data || [];
    const usable = list.filter((m) => m && m.disabled !== true && m.enabled !== false);
    if (!usable.length) throw new Error("当前没有可用的云端模型");
    C.models = usable;
    return usable[0];
  }

  function buildPrompt(face) {
    const name = EMOTION_ZH[face.emotion] || face.emotion;
    const pct = Math.round((face.confidence || 0) * 100);
    const probs = Object.entries(face.probabilities || {})
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([k, v]) => `${EMOTION_ZH[k] || k} ${Math.round(v * 100)}%`)
      .join("、");
    const pose = face.pose || {};
    const yaw = Math.round(pose.yaw || 0);
    const pitch = Math.round(pose.pitch || 0);
    const tilt = Math.max(Math.abs(yaw), Math.abs(pitch));
    const head = tilt < 8 ? "正对镜头" : tilt < 25 ? "略微侧头" : "侧脸角度较大";
    const s = C.stats;
    const statLine = s
      ? `全站累计 ${s.total} 次识别，今日 ${s.today} 次；最常见的是${EMOTION_ZH[s.dist[0]?.emotion] || "未知"}。`
      : "暂无全站统计。";

    return [
      `这次识别到的情绪是「${name}」，置信度 ${pct}%。`,
      `概率前三：${probs || "无"}。`,
      `头部姿态：${head}（yaw ${yaw}°，pitch ${pitch}°）。`,
      `画面里共 ${face.faceCount || 1} 张脸。`,
      statLine,
      "请用两句话点评这次识别：第一句点出这个情绪给人的感觉，第二句给一个轻松、具体的小建议。不要复述数字。",
    ].join("\n");
  }

  async function generateComment() {
    if (C.aiBusy) return;
    if (!C.ready) { toast(C.reason || "云端暂不可用"); return; }
    if (!C.context || !C.context.face) { toast("先识别一张脸，再来点评"); return; }
    if (Date.now() - C.lastAiAt < AI_MIN_GAP) { toast("慢一点，刚点过啦"); return; }

    const btn = $("btnAi");
    const out = $("aiOut");
    C.aiBusy = true;
    C.lastAiAt = Date.now();
    C.aiText = "";
    btn.disabled = true;
    btn.textContent = "生成中…";
    out.textContent = "";
    out.classList.add("is-typing");

    try {
      const model = await pickModel();
      C.aiCtrl = new AbortController();
      const messages = [
        {
          role: "system",
          content:
            "你是「塔菲透镜」应用里的点评助手，说话像活泼的虚拟主播，语气轻松俏皮。" +
            "只根据用户给出的识别数据说话，控制在两句话、60 字以内。" +
            "不做心理或医学判断，不编造数据以外的事实，不使用粗俗用语。",
        },
        { role: "user", content: buildPrompt(C.context.face) },
      ];

      for await (const chunk of C.client.llm.chat.completions.create({
        model: model.id,
        messages,
        stream: true,
        stream_options: { include_usage: true },
        temperature: typeof model.temperature === "number" ? model.temperature : 1,
        signal: C.aiCtrl.signal,
      })) {
        const delta = chunk.choices?.[0]?.delta;
        if (delta?.content) {
          C.aiText += delta.content;
          out.textContent = C.aiText;
        }
      }
      if (!C.aiText.trim()) {
        out.textContent = "这次没生成出内容，再点一次试试。";
      }
      $("aiHint").textContent = `由 ${model.name || model.id} 生成`;
    } catch (e) {
      const msg = errText(e);
      out.textContent = C.aiText ? C.aiText + "\n（生成中断，可以再点一次）" : "点评失败：" + msg;
      toast("点评失败：" + msg);
    } finally {
      C.aiBusy = false;
      C.aiCtrl = null;
      out.classList.remove("is-typing");
      btn.disabled = false;
      btn.textContent = C.aiText ? "再来一句" : "生成点评";
    }
  }

  /* ---------------- 抽屉交互 ---------------- */

  function openSheet() {
    const sheet = $("cloudSheet");
    if (!sheet) return;
    clearTimeout(C.closeTimer);
    sheet.hidden = false;
    requestAnimationFrame(() => sheet.classList.add("is-on"));
    refresh(true);
    const f = C.context?.face;
    $("aiHint").textContent = f
      ? `当前：${EMOTION_ZH[f.emotion] || f.emotion} ${Math.round((f.confidence || 0) * 100)}%`
      : "先识别一张脸";
    $("aiOut").textContent = C.aiText || "点下面的按钮，让塔菲用两句话点评这次识别。";
    $("btnAi").textContent = C.aiText ? "再来一句" : "生成点评";
  }

  function closeSheet() {
    const sheet = $("cloudSheet");
    if (!sheet) return;
    sheet.classList.remove("is-on");
    clearTimeout(C.closeTimer);
    C.closeTimer = setTimeout(() => { sheet.hidden = true; }, 220);
  }

  function setContext(face, source) {
    C.context = face ? { face: { ...face, faceCount: face.faceCount || 1 }, source } : null;
    if (!$("cloudSheet").hidden) {
      $("aiHint").textContent = face
        ? `当前：${EMOTION_ZH[face.emotion] || face.emotion} ${Math.round((face.confidence || 0) * 100)}%`
        : "先识别一张脸";
    }
  }

  /* ---------------- 启动 ---------------- */

  function boot() {
    init();
    if ($("btnCloud")) $("btnCloud").addEventListener("click", openSheet);
    if ($("btnCloseCloud")) $("btnCloseCloud").addEventListener("click", closeSheet);
    if ($("cloudSheet")) {
      $("cloudSheet").addEventListener("click", (e) => {
        if (e.target === $("cloudSheet")) closeSheet();
      });
    }
    if ($("btnAi")) $("btnAi").addEventListener("click", generateComment);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && $("cloudSheet") && !$("cloudSheet").hidden) closeSheet();
    });
    if (C.ready) refresh(true);
  }

  window.TaffyCloud = { record, setContext, open: openSheet, close: closeSheet, refresh };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
