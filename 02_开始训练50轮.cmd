@echo off
call "%~dp0run.cmd" train --epochs 50 --batch 4 --imgsz 640 --name traffic6_50
pause
