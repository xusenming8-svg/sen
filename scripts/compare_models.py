"""Compare COCO-80 and custom-6 models with explicit label-ID mapping."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
from roadguard import configure
configure()
from ultralytics import YOLO

data = ROOT / 'datasets' / 'traffic6'
evalroot = BASE / 'work' / 'evaluation_coco80'
model80 = YOLO(str(ROOT / 'models' / 'yolo26n.pt'))
targetnames = yaml.safe_load((data/'data.yaml').read_text())['names']
mapping = {i: next(k for k,v in model80.names.items() if v == n) for i,n in targetnames.items()}
for sub in ['images/val', 'labels/val']:
    (evalroot/sub).mkdir(parents=True, exist_ok=True)
for src in sorted((data/'images/val').glob('*.jpg')):
    dest = evalroot/'images/val'/src.name
    if not dest.exists():
        shutil.copy2(src, dest)
    rows = []
    for line in (data/'labels/val'/src.with_suffix('.txt').name).read_text().splitlines():
        values = line.split()
        if values:
            values[0] = str(mapping[int(values[0])])
            rows.append(' '.join(values))
    (evalroot/'labels/val'/src.with_suffix('.txt').name).write_text('\n'.join(rows)+'\n')
(evalroot/'data.yaml').write_text(yaml.safe_dump({'path':str(evalroot), 'train':'images/val',
    'val':'images/val','names':model80.names},sort_keys=False))
jobs = [
    ('pretrained_n', ROOT/'models/yolo26n.pt', evalroot/'data.yaml', list(mapping.values())),
    ('user_21epoch_best', ROOT/'runs/train/traffic6_50/weights/best.pt', data/'data.yaml', None),
]
if (ROOT/'models/yolo26s.pt').exists():
    jobs.append(('pretrained_s', ROOT/'models/yolo26s.pt', evalroot/'data.yaml',list(mapping.values())))
for name in ['traffic6_low_lr_pilot','traffic6_gentle_pilot']:
    if (ROOT/'runs/train'/name/'weights/best.pt').exists():
        jobs.append((name, ROOT/'runs/train'/name/'weights/best.pt', data/'data.yaml',None))
report = {'protocol':{'images':100,'boxes':599,'imgsz':640,'batch':4,'conf':.001,'iou':.7,
    'class_names':list(targetnames.values()), 'class_id_mapping_6_to_80':mapping,
    'note':'Same images, all six class labels. Different numeric IDs explicitly remapped. COCO is seen pretraining data, not independent generalization test.'},'models':[]}
for name, weights, dataset, classes in jobs:
    # Resolve the portable custom-6 YAML before invoking the library directly.
    cfg = yaml.safe_load(dataset.read_text())
    cfg['path'] = str(dataset.parent)
    cfgpath = evalroot/(name+'.yaml')
    cfgpath.write_text(yaml.safe_dump(cfg,sort_keys=False))
    started = time.perf_counter()
    result = YOLO(str(weights)).val(data=str(cfgpath), split='val', imgsz=640, batch=4,
        device=0,workers=0,classes=classes,conf=.001,iou=.7,plots=True,
        project=str(ROOT/'runs/compare'),name=name,exist_ok=False)
    report['models'].append({'name':name,'weights':str(weights),'metrics':result.results_dict,
        'per_class':result.summary(), 'speed_ms':result.speed, 'results_dir':str(result.save_dir),
        'elapsed_seconds':time.perf_counter()-started})
    (ROOT/'reports/model_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,default=lambda v:v.item()))
print(json.dumps(report,ensure_ascii=False,indent=2,default=lambda v:v.item()))
