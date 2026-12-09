@echo off
cd /d "%~dp0"
"%~dp0..\.venv-swarmdemo\Scripts\python.exe" -m jupyterlab swarm_demo.ipynb
if errorlevel 1 pause
