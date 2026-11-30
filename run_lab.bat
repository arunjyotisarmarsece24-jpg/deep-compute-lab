@echo off
setlocal enabledelayedexpansion
title deep-compute-lab :: Autonomous Quantum & Neuromorphic Research
color 0B

:MENU
cls
echo ===============================================================================
echo            DEEP-COMPUTE-LAB: GPU, QUANTUM, NEUROMORPHIC & FPGA LAB
echo        Author: Arunjyoti Sarma ^| GitHub: arunjyotisarmarsece24-jpg/deep-compute-lab
echo ===============================================================================
echo.
echo  [NEUROMORPHIC & QUANTUM VISUAL COCKPIT]
echo    [1] Launch Live Neuromorphic-Quantum GUI Cockpit (Spikes + STDP + Entropy + VQE)
echo    [2] Generate/Export Animated Learning GIF (neuromorphic_quantum_learning.gif)
echo    [3] Run Spartan-7 FPGA Cycle-Accurate RTL Waveform Simulator (ModelSim style)
echo.
echo  [QUANTUM BENCHMARKS & VERIFICATION TESTS]
echo    [4] Run Complete 17-Test Research Verification Suite (pytest -v)
echo    [5] Run Full GHZ Statevector Simulation Benchmark (up to 27 Qubits)
echo    [6] Run Full H2 VQE Molecular Potential Energy Sweep (45 bond distances)
echo    [7] Run Quick Verification Benchmark (^< 2 min test)
echo    [8] Print Live Benchmark Metrics Summary
echo.
echo  [DAY 2 & DAY 3 AUTONOMOUS CO-PROCESSORS]
echo    [11] Day 2: Launch NeuroQ-Grid Infinite Web Cockpit (http://127.0.0.1:5050)
echo    [12] Day 3: Launch AstroQ-Neuro 3D Volumetric Brain Cockpit (http://127.0.0.1:5051)
echo    [13] Day 3: Run RTX 4050 CUDA 20q + ZNE + Space ML Benchmark (run_all.py)
echo    [14] Run ALL Tests (Day 1 + Day 2 + Day 3)
echo.
echo  [GIT & REPOSITORY OPERATIONS]
echo    [9] Commit & Push Everything to GitHub (origin/main)
echo    [10] Exit
echo.
echo ===============================================================================
set /p choice="Select an option (1-14): "

if "%choice%"=="1" goto RUN_COCKPIT
if "%choice%"=="2" goto RUN_GIF
if "%choice%"=="3" goto RUN_RTL
if "%choice%"=="4" goto RUN_TESTS
if "%choice%"=="5" goto RUN_GHZ
if "%choice%"=="6" goto RUN_VQE
if "%choice%"=="7" goto RUN_QUICK
if "%choice%"=="8" goto RUN_METRICS
if "%choice%"=="9" goto RUN_PUSH
if "%choice%"=="10" goto EXIT
if "%choice%"=="11" goto RUN_DAY2
if "%choice%"=="12" goto RUN_DAY3_WEB
if "%choice%"=="13" goto RUN_DAY3_ALL
if "%choice%"=="14" goto RUN_ALL_TESTS

echo Invalid choice. Please try again.
pause
goto MENU

:RUN_COCKPIT
cls
echo [DEEP COMPUTE LAB] Launching Live Neuromorphic-Quantum Research Cockpit...
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/live_cockpit.py
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_GIF
cls
echo [DEEP COMPUTE LAB] Exporting 35-frame high-resolution animated learning GIF...
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/live_cockpit.py --export-gif --steps 35
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_RTL
cls
echo [DEEP COMPUTE LAB] Simulating Spartan-7 Verilog RTL and generating digital waveforms...
cd /d "%~dp0\day1\gpu-quantum-sim"
python hardware/sim/rtl_waveform_viewer.py
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_TESTS
cls
echo [DEEP COMPUTE LAB] Running complete 17-test suite...
cd /d "%~dp0\day1\gpu-quantum-sim"
python -m pytest tests/ -v
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_GHZ
cls
echo [DEEP COMPUTE LAB] Running full GHZ statevector simulation benchmark...
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/ghz_benchmark.py --max-qubits 30 --runs 5
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_VQE
cls
echo [DEEP COMPUTE LAB] Running full H2 VQE potential energy curve sweep (0.30 - 2.50 A)...
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/h2_vqe.py --step 0.05
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_QUICK
cls
echo [DEEP COMPUTE LAB] Running quick verification benchmark...
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/ghz_benchmark.py --quick
python src/h2_vqe.py --quick
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_METRICS
cls
echo [DEEP COMPUTE LAB] Research Summary:
cd /d "%~dp0\day1\gpu-quantum-sim"
python src/print_summary.py
cd /d "%~dp0"
echo.
pause
goto MENU

:RUN_PUSH
cls
echo [DEEP COMPUTE LAB] Pushing all updates to GitHub repository (origin/main)...
cd /d "%~dp0"
git add .
git commit -m "feat: Add Live Neuromorphic-Quantum Cockpit, animated telemetry GIF, synthesizable Verilog RTL, and 17 verification tests"
git push origin main
echo.
pause
goto MENU

:RUN_DAY2
cls
echo [DEEP COMPUTE LAB] Launching Day 2 NeuroQ-Grid Cockpit (http://127.0.0.1:5050)...
cd /d "%~dp0\day2\neuroq-grid"
start http://127.0.0.1:5050
python -m neuroq_grid.web_dashboard.app
cd /d "%~dp0"
pause
goto MENU

:RUN_DAY3_WEB
cls
echo [DEEP COMPUTE LAB] Launching Day 3 AstroQ-Neuro 3D Volumetric Brain Cockpit (http://127.0.0.1:5051)...
cd /d "%~dp0\day3\astroq-neuro-copilot"
start http://127.0.0.1:5051
python -m astroq_neuro.web_dashboard.app
cd /d "%~dp0"
pause
goto MENU

:RUN_DAY3_ALL
cls
echo [DEEP COMPUTE LAB] Running Day 3 RTX 4050 CUDA 20q, ZNE, Space ML & 3D Brain Suite...
cd /d "%~dp0\day3\astroq-neuro-copilot"
python run_all.py
cd /d "%~dp0"
pause
goto MENU

:RUN_ALL_TESTS
call "%~dp0\run_tests.bat"
goto MENU

:EXIT
echo Exiting Deep Compute Lab. Keep building beasts!
exit /b 0
