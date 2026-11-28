# 进度记录 · 塔菲透镜（情绪识别 + 头套）

> 最后更新：2026-11-25 23:40
> 状态：**功能完成并已验证；云端档案 + AI 点评已上线**

---

## 一、整体做了什么

### 1. 情绪识别模型（已完成）

| | 旧 | 新 |
| --- | --- | --- |
| 模型 | FER+ (`emotion-ferplus-8.onnx`) | **HSEmotion EfficientNet-B0** (`emotion_hsemotion_b0.onnx`) |
| 输入 | 64×64 灰度 | 224×224 彩色，按人脸框比例对齐 |
| 类别 | 8 类 | **仍是同样 8 类**：生气/轻蔑/厌恶/害怕/开心/平静/难过/惊讶 |

`testdata/lena.jpg`：平静 75.8%，单帧约 18-20ms。

### 2. 面部跟踪（已完成）

- **MediaPipe FaceLandmarker**：478 关键点 + yaw/pitch/roll + 4×4 姿态矩阵
- 单帧 13~20ms，纯 CPU
- 加载失败自动退化到 YuNet 5 关键点

### 3. 头套合成（已完成）

后端只返回双眼等锚点的归一化坐标，**前端 canvas 用两点相似变换贴合**，
实时预览零额外往返延迟；情绪切换有 EMA + 2 帧领先 + 260ms 迟滞防抖。

### 4. 8 张头套素材（已完成）

| 情绪 | 素材 | | 情绪 | 素材 |
| --- | --- | --- | --- | --- |
| 平静 | `1.png` | | 生气 | `6.png` |
| 开心 | **`gen_happiness.png`** | | 厌恶 | **`gen_disgust.png`** |
| 惊讶 | `2.png` | | 害怕 | `9.png` |
| 难过 | `3.png` | | 轻蔑 | `7.png` |

> `4.png`（254×258 躺姿）、`8.png`（137×147）分辨率太低，抠图会切断头发，
> 用 2 次图像生成额度做了同风格替代图。想换回去就改 `tools/segment_masks.py` 的 `SOURCES` 重跑。

素材流水线：`tools/segment_masks.py` → `tools/detect_anchors.py` → `tools/build_masks.py`

### 5. 前端（已完成）

暗场演播室风格，布局：
- 左：舞台（照片/摄像头）→ 工具栏 → **头套道具条**（8 个头套一排，可点选固定）
- 右：主情绪卡 → 8 类分布 → **头部姿态圆盘** → 统计

---

## 二、今天（11-25）修掉的问题

| 问题 | 原因 | 处理 |
| --- | --- | --- |
| 多人同框只认出一张脸 | `min_face_detection_confidence=0.5` 太严 | 降到 **0.33**，现在两张都能检出 |
| 下巴过渡是一片白雾 | 肤色采样点取到了衣领（白色），把渐变染白 | 采样改到脸颊左右两侧、眼下方 0.34×眼间距 |
| 下巴是生硬的水平切线 | 渐变带是矩形 | 改成 **U 形**（中间深两侧浅），边缘自然成下颌弧线 |
| 各张头套明暗不一致 | 部分原图偏暗发灰 | 加 `_auto_tone()`：自动色阶 + 饱和度 ×1.10 |
| 各张头套大小不一致 | 头宽/眼间距比例不同 | 按比例开方归一化 `scale`（2.35~3.75 → 1.6~2.0） |
| 右侧面板超出、需要滚动 | 头套网格占了约 190px | **头套挪到舞台下方做成道具条** |
| 面板中间空一大块 | 移走头套后留下空洞 | 补了**头部姿态圆盘**（真实数据，不是填充） |
| 工具栏按钮被裁 | flex 组溢出容器 | `.toolbar-right` 加 `flex:1 1 320px; min-width:0` |
| 微调面板把页面撑出屏幕 | 面板在流内 | 改成**浮层**（绝对定位挂在工具栏下） |
| 手机端标题折行 | 标题没 nowrap + 状态胶囊太宽 | `white-space:nowrap` + 窄屏收缩 |
| 页面总高度超一屏 | 舞台高度没算道具条 | 舞台 `max-height: calc(100vh - 362px)` |

---

## 三、验证结果

用无头 Chrome + DevTools 协议（`_work/cdp_shot.py`）实测：

| 场景 | 结果 |
| --- | --- |
| 照片上传 → 识别 → 戴头套 | ✅ 平静 75%，贴合正常 |
| 多人同框 | ✅ 2 张脸各自戴头套，#1/#2 切换正常 |
| 手动锁定头套 | ✅ 点选后固定，提示「已固定」 |
| **摄像头实时（真人视频源）** | ✅ **17 FPS / 20ms**，头套跟随，姿态实时更新 |
| 保存图片 | ✅ 无 JS 异常 |
| 微调浮层 | ✅ 滑杆 1.00× / -0.30 正常 |
| 窄屏 430×880 | ✅ 单列布局、无溢出 |
| 全部接口 | ✅ health / masks / analyze / analyze_frame |

> 摄像头测试用的是 `--use-file-for-fake-video-capture` 喂一段由 lena.jpg 生成的 Y4M 视频，
> 不是真实摄像头——**真人坐镜头前这一项还需要你亲自跑一次**。

---

## 四、还没做的

1. **真人摄像头验证**：开摄像头看跟手程度、表情切换会不会乱跳
   - 觉得偏上/偏下就先动「微调」滑杆，找到合适值后写回配置
2. **情绪切换阈值**：只在静态图上验证过，真人连续表情下的手感可能要调
   - `static/js/app.js` 的 `trackFaces()`：`0.06` 领先阈值、`260` 保持时间

---

## 五、参数对照表

| 想改什么 | 改哪里 |
| --- | --- |
| 头套默认大小 / 上下位置 | `tools/build_masks.py` 的 `DEFAULT_SCALE` `DEFAULT_DY` |
| 单个头套大小 | `static/masks/masks.json` 对应项的 `scale` |
| 下巴裁切线 | `tools/anchors.json` 对应项的 `cut`（0.74~1.0，越大留得越多） |
| 下巴过渡带高度 | `tools/build_masks.py` 的 `_neck_fade()` 里 `inter * 0.30` |
| 自动色阶力度 | `tools/build_masks.py` 的 `_auto_tone()`：`0.75` 拉伸、`1.10` 饱和 |
| 人脸检测灵敏度 | `emotion_engine.EmotionEngine.__init__` 的 `det_threshold`（0.33） |
| 情绪切换灵敏度 | `static/js/app.js` 的 `trackFaces()` |
| 配色 | `static/css/style.css` 顶部 `:root` |

改完素材要重跑：

```bash
python tools/build_masks.py
```

---

## 六、已知取舍

1. **Q 版比例导致下巴对不齐**：二次元大头眼睛极大，按双眼对齐后动漫下巴会落在真人嘴唇上方。
   现在用「整头放大 1.6~2.0 倍 + U 形肤色渐变」处理，视觉上像戴头套，但做不到严丝合缝。
   要精确得上 3D 网格变形，成本高很多。
2. **`models/anime_seg.onnx` 176MB**：只在生成素材时用一次，跑起来不需要。
3. **`_work/` 里有 15 个 `chrome-profile-*` 目录**：截图脚本每次新建一个（避免缓存），
   属于临时产物，可以直接删（没有自动删，避免误删）。

---

## 七、文件清单

```
新增
  static/masks/*.png (8) + masks.json     头套素材
  tools/segment_masks.py                  抠图
  tools/detect_anchors.py                 双眼标定
  tools/build_masks.py                    裁切/过渡/色阶/清单
  tools/anchors.json                      锚点与裁切参数
  igve/gen_happiness.png                  生成图（替代 4.png）
  igve/gen_disgust.png                    生成图（替代 8.png）
  PROGRESS.md                             本文件

重写
  emotion_engine.py                       HSEmotion + MediaPipe
  app.py                                  新增 /api/masks、/masks/<file>
  templates/index.html
  static/css/style.css
  static/js/app.js
  README.md
  requirements.txt
  download_models.py
  start.bat

删除
  models/emotion-ferplus-8.onnx           旧模型
```

---

## 十一、云服务接入（2026-11-25 深夜）

### 开通

应用「情绪头套相机」`wbapp_BwZK6MCddJwZkHztFbg3aO` 已开通云服务，
`publicConfig`：

| 字段 | 值 |
| --- | --- |
| endpoint | `https://emotion-mask-camera.app.workbuddy.host` |
| publishableKey | `wbpk_BwZK6MCddJwZkHztFbg3aO_…`（前端可见，服务端按 Origin 校验） |
| oauthRelayBaseUrl | `https://www.workbuddy.cn/v2/as/genie-baas/oauth` |

SDK 用 `@dev` 的 IIFE 构建，**下载到 `static/vendor/workbuddy-cloud-sdk.js` 自托管**
（不依赖 jsDelivr，国内访问更稳），全局名 `WorkBuddyCloud`。

### 用到的两个模块

| 模块 | 用途 | 位置 |
| --- | --- | --- |
| Database | 每次识别写一条情绪记录；读全站统计与最近记录 | `emotion_records` 表 + `emotion_stats()` RPC |
| LLM API | 「塔菲点评」：根据情绪/概率/姿态/全站数据流式生成两句点评 | `static/js/cloud.js` |

### 数据表

```sql
CREATE TABLE emotion_records (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  emotion TEXT NOT NULL CHECK (emotion IN (...8 类...)),
  confidence DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0 AND 1),
  probabilities JSONB NOT NULL DEFAULT '{}',
  pose JSONB,
  face_count INTEGER NOT NULL DEFAULT 1 CHECK (face_count BETWEEN 1 AND 20),
  source TEXT NOT NULL DEFAULT 'photo' CHECK (source IN ('photo','camera')),
  mask_key TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
```

**刻意没有 `owner_id`**：这张表存的是匿名事件，不含照片、人脸特征或任何身份信息，
所以按「公开内容」建 RLS —— `SELECT USING (true)`、`INSERT WITH CHECK (true)`，
**不建 UPDATE / DELETE 策略**，匿名改删一律被拒。

`emotion_stats()` 是 `SECURITY INVOKER` 的只读聚合函数，RLS 照常生效。

### 前端

- `static/js/cloud.js`：初始化、写入、统计、AI 流式点评、抽屉交互
- `templates/index.html`：顶栏「云端」按钮 + 抽屉（统计 / 占比 / 点评 / 最近记录）
- `static/js/app.js`：照片识别成功、摄像头「拍一张」各触发一次上报；`renderResult` 把当前这张脸交给云端模块做点评上下文

### 验证结果（正式域名实测）

| 检查项 | 结果 |
| --- | --- |
| 页面加载 | `status ready`、`TaffyCloud` 就绪、状态点为绿色 |
| 写库 | 上传照片后 `emotion_records` 新增 1 行（neutral 0.7494，含 pose） |
| 读回 | 抽屉显示「累计 2 / 今日 2 / 最常见 平静」，占比条与最近记录同步 |
| AI 点评 | 流式返回两句中文点评，正常结束 |
| 匿名 UPDATE | `42501` 拒绝 |
| 匿名 DELETE | `42501` 拒绝 |
| 非法 emotion / confidence | `23514` 约束拦截 |
| 本地 127.0.0.1 | 明确提示「云端功能请在正式网址使用」，主功能不受影响 |

### 已知边界

- 云端按来源域名校验，**本地 `python app.py` 调不通云端**，这是平台设计，不是 bug。
- 记录是**全站匿名统计**，不是「我的历史」；要看个人历史需要登录体系，
  本次没有引入登录（无法在无真实收件箱/手机号的情况下完成登录验证）。
- 写入是公开的，理论上可被刷；前端做了 1.5s 同结果去重，服务端限流需要后续加。
