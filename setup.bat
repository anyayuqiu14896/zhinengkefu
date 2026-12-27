@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 智能客服 - 一键安装
echo.
echo  ============================================
echo      智能客服系统 一键安装（首次运行）
echo  ============================================
echo.
echo  [1/3] 安装依赖（首次需要几分钟，请耐心等待）...
python -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 (
    echo.
    echo  [提示] 依赖安装失败，可尝试手动运行：pip install -r requirements.txt
    pause
    exit /b 1
)
echo.
echo  [2/3] 下载向量模型（国内镜像，约 95MB）...
if not exist "models\bge-small-zh-v1.5\model.safetensors" (
    python download_model.py
) else (
    echo  模型已存在，跳过下载。
)
echo.
echo  [3/3] 构建向量库...
python -c "from rag_engine import get_engine; e=get_engine(); print('向量化后端:', e.embedding_backend); print('知识库条目数:', e.collection.count())"
echo.
echo  全部完成！以后双击 start.bat 即可启动。
echo.
pause
