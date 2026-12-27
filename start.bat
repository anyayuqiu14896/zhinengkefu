@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 智能客服系统
echo.
echo  ============================================
echo         智 能 客 服 系 统  启 动 中
echo  ============================================
echo.
echo  启动完成后会自动打开浏览器，若未自动打开请手动访问：
echo      http://localhost:8501
echo.
echo  （关闭本窗口即可停止服务）
echo.
start "" http://localhost:8501
python -m streamlit run app.py --server.port 8501 --server.headless true
pause
