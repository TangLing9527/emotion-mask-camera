@echo off
chcp 65001 >nul
title 塔菲透镜 · 情绪识别与头套
cd /d "%~dp0"

set "PY=D:\envs\facemood\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\miniconda3\envs\facemood\python.exe"

if not exist "%PY%" (
  echo [!] 没找到 facemood 环境，正在用 conda 创建...
  conda create -n facemood -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.11
  if exist "D:\envs\facemood\python.exe" set "PY=D:\envs\facemood\python.exe"
)

if not exist "%PY%" (
  echo [X] 环境创建失败，请手动执行:
  echo     conda create -n facemood python=3.11
  pause
  exit /b 1
)

if not exist "models\emotion_hsemotion_b0.onnx" (
  echo [*] 首次运行，下载模型中...
  "%PY%" download_models.py
)

echo [*] 检查依赖...
"%PY%" -c "import cv2, onnxruntime, flask, mediapipe" 2>nul
if errorlevel 1 (
  echo [*] 安装依赖...
  "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
)

if not exist "static\masks\masks.json" (
  echo [*] 生成头套素材...
  "%PY%" tools\build_masks.py
)

echo [*] 启动服务...
"%PY%" app.py
pause
