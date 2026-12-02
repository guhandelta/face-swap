@echo off
rem Starts Fast Swap with head swap mode enabled. Start ComfyUI first (start_comfy.bat).
rem To use it from your phone or Mac, change --host to 0.0.0.0 and open
rem http://<this PC's IP>:8000 (only on a network you trust; there is no login).
cd /d "%~dp0.."
set FASTSWAP_HEAD_BACKEND=comfy-kontext
set FASTSWAP_COMFY_URL=http://127.0.0.1:8188
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
