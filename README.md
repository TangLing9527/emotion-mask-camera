# 塔菲透镜 · 情绪识别与实时头套

摄像头/照片里的人脸 → 识别 8 类情绪 → 自动戴上对应表情的「永雏塔菲」头套。
识别全部在本地 CPU 完成，**画面和人脸都不上传**；只有情绪数值会匿名上云，用于全站统计和 AI 点评。

在线使用：https://emotion-mask-camera.app.workbuddy.host/?sharecode=6NM6D65LCS

![emotion](https://img.shields.io/badge/emotion-8%20classes-FF7FA8) ![model](https://img.shields.io/badge/model-HSEmotion%20B0%2FAffectNet-E9B45C) ![landmark](https://img.shields.io/badge/landmark-478%20points-6FE0B0) ![cpu](https://img.shields.io/badge/inference-CPU-94A3B8)

---

## 快速开始

**双击 `start.bat`** —— 自动挑环境、装依赖、下载模型、启动服务并打开浏览器。

手动：

```bash
conda activate facemood
cd <项目目录>
python download_models.py   # 首次运行：拉取模型（推理必需约 19 MB，离线抠图模型 176 MB 可选）
python app.py               # 浏览器访问 http://127.0.0.1:5000
```

> 模型权重不随仓库分发（体积原因），`start.bat` 会自动调用 `download_models.py`。

---

## 两个模式

**照片**：拖入 JPG/PNG/WEBP，自动识别**所有人脸**、各自戴上头套，可保存成图。
**摄像头**：授权后头套实时跟随头部，表情变了头套跟着换。

右侧面板给出情绪分布、置信度、头部姿态；头套列表可以**手动固定**某一张脸（再点一次恢复跟随情绪）。
工具栏的「微调」可以单独调头套大小与上下位置。

---

## 情绪 → 头套

| 情绪 | 头套原图 | 情绪 | 头套原图 |
| --- | --- | --- | --- |
| 平静 neutral | 1.png | 生气 anger | 6.png |
| 开心 happiness | gen_happiness.png | 厌恶 disgust | gen_disgust.png |
| 惊讶 surprise | 2.png | 害怕 fear | 9.png |
| 难过 sadness | 3.png | 轻蔑 contempt | 7.png |

> `4.png`（254×258，躺姿全身图）和 `8.png`（137×147）分辨率太低，抠图会把头发整片切断，
> 所以这两类改成用同风格重制的 `gen_*.png`（1024×1024），角色与画风保持一致。

---

## 模型

| 环节 | 模型 | 大小 |
| --- | --- | --- |
| 人脸检测 + 478 关键点 + 头部姿态 | MediaPipe FaceLandmarker | 3.6 MB |
| 情绪分类（8 类） | HSEmotion EfficientNet-B0（AffectNet/AFEW） | 15.3 MB |
| 兜底人脸检测 | YuNet | 227 KB |
| 动漫头套抠图（离线一次性） | isnet-anime | 176 MB |

情绪模型从原来的 **FER+** 换成 **HSEmotion**：同样是 8 个类别（生气/轻蔑/厌恶/害怕/开心/平静/难过/惊讶），
但训练数据是 AffectNet + AFEW，正脸、侧光、小图上的稳定性和准确率都明显好于 FER+，
而且输入是 224×224 彩色对齐人脸，不再依赖 64×64 灰度图。

没有 MediaPipe 时自动退化到 YuNet 5 关键点，头套只能跟随平移/缩放/旋转，不带头部姿态。

---

## 头套是怎么贴上去的

1. 后端返回每张脸的**两只眼睛归一化坐标**（以及嘴、下巴、下巴尖等锚点）。
2. 前端用两点相似变换（尺度 + 旋转 + 平移）把 PNG 的双眼对齐到人脸的双眼，
   `mask.scale` 再整体放大到能盖住整个头。
3. 变换在 `canvas` 里直接做，**不走服务端往返**，所以实时预览是零额外延迟的。
4. 情绪切换有迟滞（EMA 平滑 + 连续 2 帧领先 + 260ms 保持），避免表情边缘抖动时头套乱闪。

素材加工脚本（`tools/`）：

```
tools/segment_masks.py    # 用 isnet-anime 抠出透明底原图 → _work/cut/
tools/detect_anchors.py   # 自动定位双眼，结果写 tools/anchors.json（可手改）
tools/build_masks.py      # 裁掉身体、下巴以下肤色过渡、统一尺寸 → static/masks/
```

`anchors.json` 里每张图都可以单独调 `cut`（下巴以下保留多少）和 `scale`、`dy`（默认放大倍数 / 上下偏移）。

---

## 目录结构

```
smile/
├── app.py                  Flask 服务（页面 + 3 个接口）
├── emotion_engine.py       检测 → 关键点 → 对齐 → 情绪分类
├── download_models.py      模型下载（带镜像与断点续传）
├── start.bat
├── models/                 模型文件
├── igve/                   头套原图
├── static/
│   ├── css/style.css       暗场演播室主题
│   ├── js/app.js           相似变换 / 平滑 / 绘制
│   ├── js/cloud.js         云端记录、统计、AI 点评
│   ├── vendor/             云服务 SDK（自托管 IIFE）
│   └── masks/              生成好的透明底头套 + masks.json
├── templates/index.html
└── tools/                  素材流水线脚本
```

---

## 云端（可选）

顶栏「云端」打开情绪档案：累计记录、今日新增、全站情绪占比、最近记录，以及「塔菲点评」——调用云端大模型，根据当前这张脸的情绪、概率和姿态生成两句点评。

- **存什么**：`emotion_records` 表只有情绪标签、8 类概率、头部姿态角、人脸数、来源（照片/实时）、时间。**没有照片、没有人脸特征、没有身份信息**。
- **权限**：RLS 只放行 `SELECT` 与 `INSERT`，匿名改删会被拒（`42501`），字段还有 `CHECK` 约束兜底。
- **本地用不了**：云端按来源域名校验，`127.0.0.1` 会被拒，页面会明确提示「云端功能请在正式网址使用」；识别和头套不受影响。

积分/额度由云服务环境统一计费，AI 点评做了 3 秒最小间隔，避免连点刷额度。

---

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 模型状态、8 类元信息、可用头套 |
| GET | `/api/masks` | 头套清单（文件、尺寸、双眼锚点、缩放参数） |
| POST | `/api/analyze` | `multipart: image`；返回人脸框 + 情绪 + 锚点 + 标注图 |
| POST | `/api/analyze_frame` | JSON `{"image":"data:image/jpeg;base64,..."}`；只返回坐标与概率 |

单张照片上限 16 MB；`http://127.0.0.1:5000/#camera` 直接进摄像头页。

---

## 常见问题

**摄像头打不开** —— 浏览器要求安全上下文，必须用 `http://127.0.0.1:5000` 或 `localhost` 访问；
不能直接双击 HTML 文件。提示被占用就先关掉会议软件。

**头套对不齐** —— 先看「检测框」开关确认人脸框是否正常；侧脸超过 45° 时关键点会飘。
也可以用「微调」手动改大小和上下位置。

**头套位置想固定** —— 右侧头套列表点一下即可锁定，再点一次恢复跟随情绪。

**识别不准** —— 极端侧脸、强逆光、口罩遮挡效果会下降；正脸 + 均匀光线最准。
8 类里没有「疲惫」「思考」这类复合情绪，只会归到最接近的一类。

**端口被占用** —— `set PORT=8000 && python app.py`。

---

## 模型与许可

- HSEmotion（`av-savchenko/face-emotion-recognition`）：Apache-2.0
- MediaPipe FaceLandmarker：Apache-2.0
- YuNet：OpenCV Zoo，Apache-2.0
- isnet-anime / anime-seg：仅用于离线生成素材

头套形象版权归**永雏塔菲**及其版权方所有，本项目仅作学习演示、不作商用。
情绪识别结果不具备心理学或医学诊断意义。
