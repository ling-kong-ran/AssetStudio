@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================
echo   AssetStudio Dev 网页调试服务 (前端 HMR + 后端热重启)
echo   地址: http://127.0.0.1:5173
echo   按 Ctrl+C 停止服务
echo ====================================================
npm run dev:web
pause
