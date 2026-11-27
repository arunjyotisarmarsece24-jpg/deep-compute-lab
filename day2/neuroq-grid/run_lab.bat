@echo off
title NeuroQ-Grid - Neuromorphic-Quantum Power Grid Lab
cd /d "%~dp0"
:menu
cls
echo ============================================================================
echo   NEUROQ-GRID : NEUROMORPHIC-QUANTUM AUTONOMOUS GRID CO-PROCESSOR
echo   Linked with: deep-compute-lab (CUDA-Q SpinOperator + Spartan-7 Q8.8 RTL)
echo ============================================================================
echo   [1] Run Full Benchmark Suite + Generate All Plots and Animated GIF
echo   [2] Launch Live Web Command Center (http://127.0.0.1:5050)
echo   [3] Run Full Pytest Verification Suite
echo   [4] Run N-2 Severe Blackout Scenario
echo   [5] Exit
echo ============================================================================
set "choice="
set /p choice=Select option [1-5]: 
if defined choice set "choice=%choice: =%"

if "%choice%"=="1" goto opt1
if "%choice%"=="2" goto opt2
if "%choice%"=="3" goto opt3
if "%choice%"=="4" goto opt4
if "%choice%"=="5" exit /b 0
goto menu

:opt1
python run_all.py
echo.
pause
goto menu

:opt2
echo Opening browser to http://127.0.0.1:5050 after server starts...
start "" cmd /c "timeout /t 3 >nul && start http://127.0.0.1:5050"
python -m neuroq_grid.web_dashboard.app
echo.
pause
goto menu

:opt3
python -m pytest -v
echo.
pause
goto menu

:opt4
python run_all.py --scenario n2_blackout
echo.
pause
goto menu
