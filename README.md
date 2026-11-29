# Road Guard 道路障碍物识别

Road Guard 是道路预警项目的视觉原型。它用 YOLO 检测视频或图片中的车辆、行人与其他目标，用 OpenCV 读取画面并绘制结果。雷达部分目前提供离线时间匹配演示，可用模拟数据学习如何处理迟到、过旧和缺失的雷达帧。实体雷达接入、相机与雷达标定及碰撞预警还需要开发和验证。

## Windows 快速开始

安装 64 位 Python 3.12，在仓库目录打开 PowerShell。有支持 CUDA 12.8 的 NVIDIA 驱动时运行 `powershell -ExecutionPolicy Bypass -File .\setup.ps1`。使用 CPU 时运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -CpuOnly
```

下载上游模型和一张演示图片，再运行单图识别。把 `--device cpu` 换成 `--device 0` 可使用 NVIDIA GPU。

```powershell
New-Item -ItemType Directory -Force models, datasets | Out-Null
Invoke-WebRequest 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt' -OutFile models/yolo26n.pt
Invoke-WebRequest 'https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg' -OutFile datasets/bus.jpg
.\run.cmd infer --source datasets/bus.jpg --model yolo26n.pt --device cpu
```

在 `runs/predict/` 下打开本次生成的带框图片和 `detections.jsonl`。可以对照类别、置信度和像素坐标，观察修改 `--conf` 后哪些检测框会留下。

## 雷达时间匹配练习

```powershell
.\.venv\Scripts\python.exe scripts/sensor_replay_check.py self-check
.\.venv\Scripts\python.exe scripts/sensor_replay_check.py demo
```

查看 `evidence/hardware_independent_replay/` 下本次生成的两份模拟时间轴、`time_alignment.csv` 和 `summary.json`。试着解释为什么采样时间更近的雷达帧可能因为到得太晚而无法使用。离线检查真实录制数据时，输入时间戳须先对齐到同一个时钟。查看 `scripts/sensor_replay_check.py check --help` 了解参数。

## 训练与协作

```powershell
.\run.cmd prepare
.\run.cmd data-check --data datasets/traffic6/data.yaml
.\run.cmd train --data datasets/traffic6/data.yaml --epochs 3 --device 0 --name first_trial
```

`prepare` 会从上游下载 COCO 标注和选中的 600 张图片。首次下载的标注包约 241 MiB。可将训练命令改为 `--device cpu`，训练通常会更慢。[数据与标注指南](数据与标注指南.md)介绍自采数据和细杆标注，[雷达融合与部署说明](雷达融合与部署说明.md)介绍传感器接口与标定思路。部分历史重跑脚本需要在本地另行准备所引用的数据、权重和运行记录。

想参与开发，可以先用 Issue 写下问题和复现步骤，再从 `main` 创建分支，通过 Pull Request 提交改动。提交时附上运行命令与验证结果，并使用模拟数据或有权分享的样本。

仓库随附源码、配置模板和说明。运行环境、图片、视频、训练权重与本地工程记录由各自电脑保存。第三方模型、代码和数据按原始来源的许可使用。 [Ultralytics 许可](https://www.ultralytics.com/license) · [COCO 使用条款](https://cocodataset.org/#termsofuse) · [SegFormer 模型页](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)
