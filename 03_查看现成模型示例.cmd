@echo off
call "%~dp0run.cmd" infer --source datasets\bus.jpg --show --classes person,bicycle,car,motorcycle,bus,truck
pause
