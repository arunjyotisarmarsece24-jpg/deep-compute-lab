@echo off
title Deep Compute Lab - Full Multi-Day Test Suite (Day 1 + Day 2 + Day 3)
color 0A
cls
echo ===============================================================================
echo       DEEP COMPUTE LAB - RUNNING FULL REPO TEST SUITE (DAY 1 + DAY 2 + DAY 3)
echo ===============================================================================
echo.
echo [1/3] Running Day 1 Tests (gpu-quantum-sim)...
cd /d "%~dp0\day1\gpu-quantum-sim"
python -m pytest tests/ -v
if %ERRORLEVEL% neq 0 goto FAIL

echo.
echo [2/3] Running Day 2 Tests (neuroq-grid)...
cd /d "%~dp0\day2\neuroq-grid"
python -m pytest -v
if %ERRORLEVEL% neq 0 goto FAIL

echo.
echo [3/4] Running Day 3 Tests (astroq-neuro-copilot)...
cd /d "%~dp0\day3\astroq-neuro-copilot"
python -m pytest -v
if %ERRORLEVEL% neq 0 goto FAIL

echo.
echo [4/4] Running Day 4 Tests (cudaq-tensor-networks)...
cd /d "%~dp0\day4\cudaq-tensor-networks"
python -m pytest -v
if %ERRORLEVEL% neq 0 goto FAIL

echo.
echo ===============================================================================
echo [SUCCESS] ALL DAY 1 + DAY 2 + DAY 3 TESTS PASSED!
echo ===============================================================================
pause
exit /b 0

:FAIL
echo.
echo [FAILED] A test suite encountered an error. Review output above.
pause
exit /b 1
