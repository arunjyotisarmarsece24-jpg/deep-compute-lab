@echo off
title AstroQ-Neuro Day 3 :: CUDA Quantum, 3D Brain & Spacecraft Lab
color 0B
cd /d "%~dp0"

:MENU
cls
echo ===============================================================================
echo    ASTROQ-NEURO DAY 3 // RTX 4050 CUDA, ZNE, 3D VOLUMETRIC BRAIN & SPACE ML
echo ===============================================================================
echo.
echo   [1] Run Full Day 3 Benchmark Suite (20q CUDA, 40q MPS, ZNE, Tiny ML, Plots, GIF)
echo   [2] Launch Interactive 3D Volumetric Brain & ZNE Web Cockpit (http://127.0.0.1:5051)
echo   [3] Run Complete Day 3 Unit Test Suite (pytest -v)
echo   [4] Exit
echo.
set /p ch="Select option (1-4): "
if "%ch%"=="1" (python run_all.py & pause & goto MENU)
if "%ch%"=="2" (start http://127.0.0.1:5051 & python -m astroq_neuro.web_dashboard.app & pause & goto MENU)
if "%ch%"=="3" (python -m pytest -v & pause & goto MENU)
if "%ch%"=="4" exit /b 0
goto MENU
