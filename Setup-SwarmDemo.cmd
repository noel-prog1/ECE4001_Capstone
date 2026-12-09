@echo off
setlocal
cd /d "%~dp0"
py -3.11 -m venv .venv-swarmdemo
if errorlevel 1 goto failed
set "SWARM_PY=%CD%\.venv-swarmdemo\Scripts\python.exe"
"%SWARM_PY%" -m pip install "jupyterlab==4.0.5" "jupyter-server==2.7.2" "ipykernel==6.25.1" "numpy==1.24.3" "matplotlib==3.7.2" "bleak==1.1.1" "bless==0.3.0" "git+https://github.com/gwangyi/pysetupdi@4b48c1da115f571e82876ee7659e78ec4d1e2ae9"
if errorlevel 1 goto failed
"%SWARM_PY%" -m ipykernel install --prefix .venv-swarmdemo --name python3 --display-name "Python 3 (SwarmRob)"
if errorlevel 1 goto failed
echo Setup complete. Open demo\Launch-SwarmDemo.cmd to run the notebook.
pause
exit /b 0

:failed
echo Setup failed. Make sure Python 3.11 and Git are installed and available.
pause
exit /b 1
