@echo off
if "%1"=="test" (
    .\.venv\Scripts\pytest.exe tests/ -v %2 %3
) else if "%1"=="lint" (
    .\.venv\Scripts\ruff.exe check src/ tests/ scripts/
    .\.venv\Scripts\ruff.exe format --check src/ tests/ scripts/
) else if "%1"=="format" (
    .\.venv\Scripts\ruff.exe format src/ tests/ scripts/
    .\.venv\Scripts\ruff.exe check --fix src/ tests/ scripts/
) else if "%1"=="demo" (
    .\.venv\Scripts\python.exe scripts/demo_phase0.py
) else (
    echo Usage: make [test^|lint^|format^|demo]
)
