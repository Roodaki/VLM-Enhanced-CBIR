@echo off
rem Double-click to start or resume all experiments. Safe at any time: a second copy stops by itself.
title CBIR training - close this window to pause
cd /d "%~dp0"
if not exist output\logs mkdir output\logs
echo Training is running. Closing this window pauses it; start this file again to resume.
echo Progress: output\logs\queue.log
"%ProgramFiles%\Git\bin\bash.exe" experiments.sh >> output\logs\queue.log 2>&1
