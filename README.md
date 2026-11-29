# Road Guard 道路障碍物识别

Road Guard 是道路预警项目的视觉原型。它用 YOLO 检测视频或图片中的车辆、行人与其他目标，用 OpenCV 读取画面并绘制结果。雷达部分目前提供离线时间匹配演示，可用模拟数据学习如何处理迟到、过旧和缺失的雷达帧。实体雷达接入、相机与雷达标定及碰撞预警还需要开发和验证。

## 下载并使用微调模型

在 GitHub 仓库点 **Code → Download ZIP** 并解压，也可以用 `git clone`。`models/` 已附带微调权重，安装依赖后即可做识别。先用 [通用 YOLO26s 权重](models/roadguard-yolo26s-traffic6.pt) 试跑。全局快门黑白相机项目还有 [单通道 YOLO26n 实验权重](models/roadguard-yolo26n-traffic6-gray.pt)。两份都识别行人、自行车、汽车、摩托车、公交车和卡车。[模型说明与评测范围](models/README.md)

支持 ONNX Runtime 的电脑或开发板可选用两份 ONNX 权重和轻量推理脚本。ESP32 等微控制器需要芯片对应的量化模型与固件。查看 [模型下载与板端兼容说明](models/README.md#onnx-与开发板)。

### Windows 快速开始

在 64 位 Windows 上解压整个 ZIP，双击 `start-roadguard.cmd`。首次联网运行会在项目目录安装 Python 和 CPU 依赖，再打开公交车识别示例。将自己的图片或视频拖到 `start-roadguard.cmd` 上，可识别该文件。结果保存在 `runs/predict/`。

想在命令行运行黑白相机实验模型时，使用 `./start-roadguard.cmd -Gray`。

### 手动安装或启用 NVIDIA GPU

安装 64 位 Python 3.12，在仓库目录打开 PowerShell。有支持 CUDA 12.8 的 NVIDIA 驱动时运行 `powershell -ExecutionPolicy Bypass -File .\setup.ps1`。使用 CPU 时运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -CpuOnly
```

下载一张公开演示图片，然后用随仓库附带的 YOLO26s 微调权重运行识别。把 `--device cpu` 换成 `--device 0` 可使用 NVIDIA GPU。

```powershell
New-Item -ItemType Directory -Force datasets | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/ultralytics/assets/b64813c026a0a8924b193afa2badba244696f0ee/im/bus.jpg' -OutFile datasets/bus.jpg
.\run.cmd infer --source datasets/bus.jpg --model roadguard-yolo26s-traffic6.pt --imgsz 960 --device cpu
```

在 `runs/predict/` 下打开本次生成的带框图片和 `detections.jsonl`。可以对照类别、置信度和像素坐标，观察修改 `--conf` 后哪些检测框会留下。

用自己的照片、视频或黑白相机导出的灰度 PNG 时，替换 `--source`。试跑单通道实验权重可用下面的命令，示例图片会由推理程序转为单通道输入。

```powershell
.\run.cmd infer --source datasets/bus.jpg --model roadguard-yolo26n-traffic6-gray.pt --imgsz 640 --device cpu
```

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
.\run.cmd train --data datasets/traffic6/data.yaml --model roadguard-yolo26s-traffic6.pt --epochs 3 --device 0 --name first_trial
```

`prepare` 会从上游下载 COCO 标注和选中的 600 张图片。首次下载的标注包约 241 MiB。可将训练命令改为 `--device cpu`，训练通常会更慢。[数据与标注指南](数据与标注指南.md)介绍自采数据和细杆标注，[雷达融合与部署说明](雷达融合与部署说明.md)介绍传感器接口与标定思路。部分历史重跑脚本需要在本地另行准备所引用的数据、权重和运行记录。

想参与开发，可以先用 Issue 写下问题和复现步骤，再从 `main` 创建分支，通过 Pull Request 提交改动。提交时附上运行命令与验证结果，并使用模拟数据或有权分享的样本。

仓库随附源码、配置模板和两份推理权重。运行环境、图片、视频、训练恢复点与本地工程记录保存在各自的电脑上。第三方模型、代码和数据按原始来源的许可使用。 [Ultralytics 许可](https://www.ultralytics.com/license) · [COCO 使用条款](https://cocodataset.org/#termsofuse) · [SegFormer 模型页](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)

## 开源许可

Road Guard 的源码和随仓库发布的微调 YOLO 权重采用 [GNU AGPL-3.0](LICENSE)。模型的训练来源、变更和上游许可见 [模型说明](models/README.md)。
