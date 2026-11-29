# Road Guard 微调权重

这两份检测模型均在 Ultralytics 8.4.210 上训练和导出。类别顺序是 `person`、`bicycle`、`car`、`motorcycle`、`bus`、`truck`。两份文件随仓库下载，可在 CPU 或兼容的 NVIDIA GPU 上运行。运行方法见 [项目 README](../README.md)。

| 权重 | 来源 | 用途 |
| --- | --- | --- |
| [roadguard-yolo26s-traffic6.pt](roadguard-yolo26s-traffic6.pt) | `traffic6_random5000_s960_v1`，保留下来的第 8 轮最佳权重 | 通用教学和图片、视频识别。三通道输入，建议 `--imgsz 960` |
| [roadguard-yolo26n-traffic6-gray.pt](roadguard-yolo26n-traffic6-gray.pt) | `traffic6_yolo26n_gray_20261117_215058_2`，灰度输入层和检测头微调试验 | 黑白相机链路的实验模型。单通道输入，建议 `--imgsz 640` |

## ONNX 与开发板

| 权重 | 输入 `images` | 用途 |
| --- | --- | --- |
| [roadguard-yolo26s-traffic6.onnx](roadguard-yolo26s-traffic6.onnx) | `float32[1,3,640,640]`，RGB | 支持 ONNX Runtime 的系统上的通用六类检测 |
| [roadguard-yolo26n-traffic6-gray.onnx](roadguard-yolo26n-traffic6-gray.onnx) | `float32[1,1,640,640]`，灰度 | 支持 ONNX Runtime 的系统上的单通道检测，模型文件较小 |

两份 ONNX 均为 FP32、opset 13、固定批量 1。输入为归一化到 `[0,1]` 的 NCHW 张量。等比例缩放后用像素值 114 填充到 640×640。输出 `output0` 为 `[1,300,6]`，每行依次是输入画布上的 `x1, y1, x2, y2`、置信度和类别 ID。推理时应按置信度过滤，并把框坐标映射回原图。

在有 ONNX Runtime 的电脑或 Linux 开发板上，可用 [轻量单图脚本](../scripts/infer_onnx.py) 检查模型。脚本仅需 ONNX Runtime、NumPy 和 Pillow。下例中的 `photo.jpg` 换成自己的图片路径。

```text
python -m pip install onnxruntime numpy pillow
python scripts/infer_onnx.py --model models/roadguard-yolo26n-traffic6-gray.onnx --source photo.jpg --output detected.png
```

ESP32-P4、ESP32-S3 等运行 ESP-DL 的开发板需要对应芯片的 `.espdl` 量化模型和 ESP-IDF 固件。ESP-DL 有官方 YOLO26n 示例。该示例使用过专门处理的模型图、量化和板端后处理，当前通用 ONNX 需做这些移植才能验证能否在板上运行。相机采集、雷达接入和实时性能要在目标板实测。 [ESP-DL YOLO26 示例](https://github.com/espressif/esp-dl/tree/master/examples/yolo26_detect) · [官方量化教程](https://github.com/espressif/esp-dl/tree/master/examples/tutorial/how_to_quantize_model/quantize_yolo26)

重新导出时，在 Ultralytics 8.4.210 环境安装 `onnx`，然后把命令中的 `.pt` 路径换成所需权重。

```text
yolo export model=models/roadguard-yolo26n-traffic6-gray.pt format=onnx imgsz=640 batch=1 device=cpu opset=13 simplify=False dynamic=False nms=False
```

## 开发评测

- 通用权重在 300 张 COCO 开发验证图上，以 960 像素独立复测得到 `mAP50–95 = 0.56146`。
- 灰度权重在软件转换的 300 张 COCO 灰度开发验证图上得到 `mAP50–95 = 0.46510`。在各自与原版模型相同的误报框预算下，汽车检出由 126 升到 133，公交由 26 降到 25，因此这轮微调未通过预设的双类别筛选条件。真实全局快门黑白相机还需要现场采样验证。
- 输出是六类目标的检测框和置信度。传感器融合、实测预警性能和细杆专用检测仍待开发或验证。

## 来源及许可

权重由本项目在 COCO 2017 子集上基于 Ultralytics YOLO26 微调。项目内有 [数据抽样](../scripts/prepare_randomized_data.py)、[训练](../scripts/background_training.py)、[灰度训练](../scripts/run_grayscale_improvement.py) 和 [推理权重导出](../scripts/export_inference_weights.py) 源码。导出保留模型结构和参数，移除训练恢复信息和本机路径。

| 权重 | 原始检查点 SHA-256 | 下载文件 SHA-256 |
| --- | --- | --- |
| 通用 | `384d271f06801bae7f44995109b2e81cefdc2ba3cda73fb181217aa3de9159eb` | `1092ab240aa7bcb6bc37df30f8d882e7ccc7fff38a00d3867e3dd4759d0f8012` |
| 单通道 | `f3b010b3c8a27440d4d8e48a5886a7244e8916858f4771cd3820855d329b35f9` | `d7c5dedcc41f5111deb3e87102b0b0a17db017797d98ab764a27ce27de0714c4` |

| ONNX 下载文件 | SHA-256 |
| --- | --- |
| 通用 | `5f6b6cffd7be37ba2f420dc8871ab30fda5e425e1f683f05608c560c1e760278` |
| 单通道 | `69cbd58237bb9fa0441e802e0ef3f365bd0edd0451b7a14376d4dd2cda90a2bd` |

上游来源与许可见 [Ultralytics v8.4.210 源码](https://github.com/ultralytics/ultralytics/tree/v8.4.210)、[YOLO26 官方预训练权重](https://github.com/ultralytics/assets/releases/tag/v8.4.0)、[AGPL-3.0 许可文本](ULTRALYTICS-LICENSE.txt)和 [COCO 数据使用条款](https://cocodataset.org/#termsofuse)。
