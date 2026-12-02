@echo off
rem Starts ComfyUI for Fast Swap's head swap mode. Leave this window open.
rem --reserve-vram keeps ~3 GB of GPU memory free for Fast Swap's own face models.
cd /d "%~dp0..\ComfyUI"
".venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8188 --reserve-vram 3
