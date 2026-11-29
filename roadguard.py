"""Local YOLO training and OpenCV starter. This is not a collision-warning system."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
os.environ.setdefault('PYTHONUTF8', '1')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def configure():
    from ultralytics import settings
    settings.update({'datasets_dir': str(ROOT / 'datasets'), 'weights_dir': str(ROOT / 'models'),
                     'runs_dir': str(ROOT / 'runs'), 'sync': False})


def model_path(value):
    path = Path(value)
    if path.exists():
        return str(path.resolve())
    if path.name == value and value.endswith('.pt'):
        return str(ROOT / 'models' / value)
    raise FileNotFoundError(value)


def load_dataset(filename):
    import yaml
    file = Path(filename).resolve()
    cfg = yaml.safe_load(file.read_text(encoding='utf-8-sig'))
    base = Path(cfg.get('path', file.parent))
    if not base.is_absolute():
        base = (file.parent / base).resolve()
    return cfg, base


def split_images(value, base):
    result = []
    for entry in value if isinstance(value, list) else [value]:
        path = Path(entry)
        path = path if path.is_absolute() else base / path
        if path.is_dir():
            result.extend(sorted(p.resolve() for p in path.rglob('*') if p.suffix.lower() in IMAGE_EXT))
        elif path.suffix == '.txt' and path.is_file():
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    p = Path(line.strip())
                    # Ultralytics resolves ./ entries relative to the list file.
                    result.append((p if p.is_absolute() else path.parent / p).resolve())
        else:
            raise ValueError(f'Missing image directory/list: {path}')
    if not result:
        raise ValueError('Empty image split')
    if len(set(result)) != len(result):
        raise ValueError('Repeated image path inside a split')
    return result


def label_for(image):
    parts = list(image.parts)
    if 'images' not in parts:
        raise ValueError(f'Expected images/... and labels/... structure: {image}')
    parts[len(parts) - 1 - parts[::-1].index('images')] = 'labels'
    return Path(*parts).with_suffix('.txt')


def inspect_data(filename, output=None):
    import cv2
    cfg, base = load_dataset(filename)
    names = cfg['names']
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else names
    paths, hashes, report = {}, {}, {'data': str(Path(filename).resolve()), 'names': names, 'splits': {}}
    for split in ('train', 'val', 'test'):
        if not cfg.get(split):
            continue
        paths[split] = split_images(cfg[split], base)
        counts, negative = Counter(), 0
        hashes[split] = set()
        for image in paths[split]:
            if not image.is_file():
                raise ValueError(f'Missing image: {image}')
            content = image.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest in hashes[split]:
                raise ValueError(f'Duplicate image content within {split}: {image}')
            hashes[split].add(digest)
            import numpy as np
            if cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError(f'Unreadable image: {image}')
            label = label_for(image)
            if not label.is_file():
                raise ValueError(f'Missing label (use explicit empty file for checked negatives): {label}')
            lines = label.read_text(encoding='utf-8-sig').splitlines()
            negative += not any(line.strip() for line in lines)
            for line in lines:
                if not line.strip():
                    continue
                values = list(map(float, line.split()))
                if len(values) != 5 or not all(math.isfinite(v) for v in values):
                    raise ValueError(f'Expected 5 finite detection values: {label}: {line}')
                cls, x, y, w, h = values
                if cls != int(cls) or not 0 <= cls < len(names):
                    raise ValueError(f'Class ID out of range: {label}')
                if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError(f'Invalid normalized box: {label}: {line}')
                if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
                    raise ValueError(f'Box outside image: {label}: {line}')
                counts[names[int(cls)]] += 1
        report['splits'][split] = {'images': len(paths[split]), 'negative_images': negative,
                                  'boxes': dict(counts), 'missing_classes': [n for n in names if not counts[n]]}
    if not all(s in paths for s in ('train', 'val')):
        raise ValueError('Both train and val splits are required')
    for a in hashes:
        for b in hashes:
            if a < b and hashes[a] & hashes[b]:
                raise ValueError(f'Exact duplicate images between {a} and {b}: data leakage')
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def check(_):
    import cv2
    import torch
    import ultralytics
    info = {'python': sys.version, 'torch': torch.__version__, 'opencv': cv2.__version__,
            'ultralytics': ultralytics.__version__, 'cuda_runtime': torch.version.cuda,
            'cuda_available': torch.cuda.is_available()}
    if info['cuda_available']:
        info['gpu'] = torch.cuda.get_device_name(0)
        a = torch.randn((512, 512), device='cuda', requires_grad=True)
        (a @ a.T).square().mean().backward()
        torch.cuda.synchronize()
        info['cuda_forward_backward'] = 'passed'
        info['gpu_memory_total_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    (ROOT / 'verification').mkdir(exist_ok=True)
    (ROOT / 'verification' / 'environment.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    if not info['cuda_available']:
        raise RuntimeError('CUDA is unavailable. Check GPU driver and GPU-enabled PyTorch installation.')


def train(args):
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available() and args.device != 'cpu':
        raise RuntimeError('CUDA unavailable; run: run.cmd check')
    if args.resume:
        YOLO(model_path(args.resume)).train(resume=True, device=args.device, workers=args.workers)
        return
    checked = inspect_data(args.data, ROOT / 'verification' / 'last_dataset_check.json')
    if checked['splits']['train']['missing_classes']:
        raise ValueError('Training has no examples for these declared classes: '+
                         ', '.join(checked['splits']['train']['missing_classes']))
    # Resolve YAML path explicitly: portable config paths are relative to their YAML file.
    import yaml
    cfg, base = load_dataset(args.data)
    cfg['path'] = str(base)
    cfg.pop('download', None)
    resolved = ROOT / '.resolved' / (Path(args.data).stem + '.yaml')
    resolved.parent.mkdir(exist_ok=True)
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    YOLO(model_path(args.model)).train(
        data=str(resolved), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, cache=False, amp=not args.no_amp,
        project=str(ROOT / 'runs' / 'train'), name=args.name, exist_ok=False,
        seed=args.seed, deterministic=True, patience=args.patience, close_mosaic=args.close_mosaic,
        optimizer=args.optimizer, lr0=args.lr0, lrf=args.lrf, cos_lr=args.cos_lr,
        freeze=args.freeze, mosaic=args.mosaic, scale=args.scale,
        plots=True, save=True, save_period=10,
        **({'warmup_bias_lr': args.warmup_bias_lr} if args.warmup_bias_lr is not None else {}))


def infer(args):
    import cv2
    from ultralytics import YOLO
    model = YOLO(model_path(args.model))
    if args.source.isdigit():
        source = int(args.source)
        if not args.show and not args.max_frames:
            raise ValueError('Webcam needs --show or --max-frames to allow stopping')
    else:
        source = args.source
    # Detection class filtering uses names, so COCO and custom class IDs cannot be confused.
    wanted = set(args.classes.split(',')) if args.classes else None
    ids = [i for i, n in model.names.items() if n in wanted] if wanted else None
    if wanted and not ids:
        raise ValueError(f'No matching class names. Model classes: {model.names}')
    out = ROOT / 'runs' / 'predict' / time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    records = out / 'detections.jsonl'
    frames = model.predict(source=source, stream=True, device=args.device, imgsz=args.imgsz,
                           conf=args.conf, classes=ids, verbose=False, save=True,
                           project=str(out.parent), name=out.name, exist_ok=True)
    # OpenCV handles image drawing and the optional live window. Bounding boxes are NOT range/TTC.
    with records.open('w', encoding='utf-8') as file:
        try:
            for index, result in enumerate(frames):
                detections = [{'class_id': int(b.cls.item()), 'name': result.names[int(b.cls.item())],
                               'confidence': float(b.conf.item()), 'xyxy': b.xyxy[0].tolist()}
                              for b in result.boxes]
                file.write(json.dumps({'frame': index, 'source': result.path,
                                       'detections': detections}) + '\n')
                if args.show:
                    canvas = result.plot()
                    cv2.putText(canvas, 'VISION DEMO - distance / TTC unknown', (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 200, 255), 2)
                    cv2.imshow('Road Guard - press Q to stop', canvas)
                    delay = 0 if Path(result.path).suffix.lower() in IMAGE_EXT else 1
                    if cv2.waitKey(delay) & 0xFF == ord('q'):
                        break
                if args.max_frames and index + 1 >= args.max_frames:
                    break
        finally:
            frames.close()
            cv2.destroyAllWindows()
    print(f'Results: {out}')


def validate(args):
    from ultralytics import YOLO
    import yaml
    inspect_data(args.data)
    cfg, base = load_dataset(args.data)
    if args.split not in cfg:
        raise ValueError(f'No {args.split} split in dataset')
    cfg['path'] = str(base)
    cfg.pop('download', None)
    resolved = ROOT / '.resolved' / ('val_' + Path(args.data).stem + '.yaml')
    resolved.parent.mkdir(exist_ok=True)
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    metrics = YOLO(model_path(args.model)).val(
        data=str(resolved), split=args.split, device=args.device, imgsz=args.imgsz,
        batch=args.batch, workers=0, plots=True, project=str(ROOT / 'runs' / 'val'),
        name=args.name, exist_ok=False)
    summary = {'model': model_path(args.model), 'data': str(Path(args.data).resolve()),
               'split': args.split, 'metrics': metrics.results_dict}
    (ROOT / 'verification').mkdir(exist_ok=True)
    (ROOT / 'verification' / f'{args.name}_metrics.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(metrics.results_dict, indent=2))


def extract(args):
    import cv2
    if args.every <= 0 or args.limit <= 0:
        raise ValueError('--every and --limit must be positive')
    video = Path(args.video).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Video FPS unknown')
    step, count, index = max(1, round(fps * args.every)), 0, 0
    prefix = video.stem + '_' + hashlib.sha256(str(video).encode()).hexdigest()[:8]
    try:
        while count < args.limit:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                dest = output / f'{prefix}_{index:08d}.jpg'
                # imencode + write_bytes supports Chinese Windows paths.
                if not dest.exists():
                    ok, buf = cv2.imencode('.jpg', frame)
                    if not ok:
                        raise ValueError('JPEG encode failed')
                    dest.write_bytes(buf.tobytes())
                count += 1
            index += 1
    finally:
        cap.release()
    print(f'{count} frames in {output}. Annotate before training; split by recording session.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('check').set_defaults(func=check)
    from pole_demo import fetch_model, segment_demo
    sub.add_parser('prepare-pole', help='Download official SegFormer pole model').set_defaults(func=fetch_model)
    pole = sub.add_parser('pole', help='Optional semantic pole segmentation on one image')
    pole.add_argument('--source', default=str(ROOT / 'datasets' / 'bus.jpg'))
    pole.add_argument('--conf', type=float, default=.5)
    pole.add_argument('--imgsz', type=int, default=1024)
    pole.add_argument('--device', default='cuda:0')
    pole.add_argument('--show', action='store_true')
    pole.set_defaults(func=segment_demo)
    prepare = sub.add_parser('prepare', help='Download a small official COCO traffic subset')
    prepare.add_argument('--train-images', type=int, default=500)
    prepare.add_argument('--val-images', type=int, default=100)
    prepare.add_argument('--cache', type=Path, default=ROOT / '.cache' / 'downloads')
    prepare.add_argument('--output', type=Path, default=ROOT / 'datasets' / 'traffic6')
    from prepare_coco import prepare as prepare_func
    prepare.set_defaults(func=prepare_func)
    data = sub.add_parser('data-check')
    data.add_argument('--data', required=True)
    data.set_defaults(func=lambda a: inspect_data(a.data, ROOT / 'verification' / 'last_dataset_check.json'))
    tr = sub.add_parser('train')
    tr.add_argument('--data', default=str(ROOT / 'datasets' / 'traffic6' / 'data.yaml'))
    tr.add_argument('--model', default='yolo26n.pt')
    tr.add_argument('--epochs', type=int, default=50)
    tr.add_argument('--imgsz', type=int, default=640)
    tr.add_argument('--batch', type=int, default=4)
    tr.add_argument('--workers', type=int, default=0)
    tr.add_argument('--device', default='0')
    tr.add_argument('--name', default='traffic6')
    tr.add_argument('--no-amp', action='store_true')
    tr.add_argument('--resume', help='Path to an interrupted run/weights/last.pt')
    tr.add_argument('--optimizer', default='auto', choices=['auto','AdamW','SGD'])
    tr.add_argument('--lr0', type=float, default=.01)
    tr.add_argument('--lrf', type=float, default=.01)
    tr.add_argument('--cos-lr', action='store_true')
    tr.add_argument('--freeze', type=int, default=0)
    tr.add_argument('--mosaic', type=float, default=1.0)
    tr.add_argument('--scale', type=float, default=.5)
    tr.add_argument('--close-mosaic', type=int, default=10)
    tr.add_argument('--patience', type=int, default=20)
    tr.add_argument('--seed', type=int, default=42)
    tr.add_argument('--warmup-bias-lr', type=float, default=None)
    tr.set_defaults(func=train)
    inf = sub.add_parser('infer')
    inf.add_argument('--source', required=True, help='Image, video, image directory, URL, or webcam index')
    inf.add_argument('--model', default='yolo26n.pt')
    inf.add_argument('--imgsz', type=int, default=640)
    inf.add_argument('--conf', type=float, default=.25)
    inf.add_argument('--device', default='0')
    inf.add_argument('--show', action='store_true')
    inf.add_argument('--classes', help='Comma-separated model class names')
    inf.add_argument('--max-frames', type=int, default=0)
    inf.set_defaults(func=infer)
    va = sub.add_parser('val')
    va.add_argument('--data', default=str(ROOT / 'datasets' / 'traffic6' / 'data.yaml'))
    va.add_argument('--model', required=True)
    va.add_argument('--split', choices=['val', 'test'], default='val')
    va.add_argument('--imgsz', type=int, default=640)
    va.add_argument('--batch', type=int, default=4)
    va.add_argument('--device', default='0')
    va.add_argument('--name', default='evaluation')
    va.set_defaults(func=validate)
    ex = sub.add_parser('frames')
    ex.add_argument('--video', required=True)
    ex.add_argument('--output', default=str(ROOT / 'datasets' / 'to_annotate'))
    ex.add_argument('--every', type=float, default=1.0, help='Seconds between sampled frames')
    ex.add_argument('--limit', type=int, default=1000)
    ex.set_defaults(func=extract)
    args = p.parse_args()
    configure()
    (ROOT / 'models').mkdir(exist_ok=True)
    args.func(args)


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
