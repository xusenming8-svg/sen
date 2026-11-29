@echo off
chcp 65001 >nul
echo This requires your completed and checked custom10 dataset.
call "%~dp0run.cmd" data-check --data datasets\custom10\data.yaml
if errorlevel 1 goto finish
call "%~dp0run.cmd" train --data datasets\custom10\data.yaml --model yolo26s.pt --epochs 100 --batch 2 --imgsz 960 --name custom10_s960 --optimizer AdamW --lr0 0.0001 --lrf 0.1 --cos-lr --warmup-bias-lr 0 --mosaic 0.3 --scale 0.2 --patience 25
:finish
pause
