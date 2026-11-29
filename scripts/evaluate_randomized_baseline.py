"""Choose a starting checkpoint on fixed validation images; never evaluate the local test split here."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil,sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from roadguard import configure
configure()
from ultralytics import YOLO
DATA=ROOT/'datasets/traffic6_random5000_v1'
if not (DATA/'integrity_check.json').exists():raise RuntimeError('Dataset preparation/check has not completed')
OUT=ROOT/'reports'/('randomized_baseline_'+datetime.now(ZoneInfo('America/Tijuana')).strftime('%Y%m%d_%H%M%S'))
OUT.mkdir()
original=YOLO(str(ROOT/'models/yolo26s.pt'))
names=yaml.safe_load((DATA/'data.yaml').read_text())['names']
mapping={i:next(k for k,v in original.names.items() if v==n) for i,n in names.items()}
eval80=ROOT.parent.parent/'work/randomized_eval80'
for split in ['images/val','labels/val']:(eval80/split).mkdir(parents=True,exist_ok=True)
for src in (DATA/'images/val').glob('*.jpg'):
    shutil.copy2(src,eval80/'images/val'/src.name)
    rows=[]
    for row in (DATA/'labels/val'/src.with_suffix('.txt').name).read_text().splitlines():
        values=row.split()
        if values:values[0]=str(mapping[int(values[0])]);rows.append(' '.join(values))
    (eval80/'labels/val'/src.with_suffix('.txt').name).write_text('\n'.join(rows))
report={'recorded_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(),'dataset':str(DATA),
 'dataset_manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),
 'protocol':{'split':'val','imgsz':960,'batch':4,'conf':.001,'iou':.7,'classes':list(names.values()),'mapping_6_to_80':mapping,
 'warning':'No local test performance evaluated; COCO was already used by upstream pretraining.'},'models':[]}
for label,weights,folder,classes in [('original_s',ROOT/'models/yolo26s.pt',eval80,list(mapping.values())),
      ('previous_best_s',ROOT/'runs/train/traffic6_s960_background/weights/best.pt',DATA,None)]:
    cfg={'path':str(folder),'train':'images/val','val':'images/val','names':original.names} if classes else yaml.safe_load((DATA/'data.yaml').read_text())
    config=OUT/(label+'.yaml');config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    metrics=YOLO(str(weights)).val(data=str(config),split='val',imgsz=960,batch=4,conf=.001,iou=.7,classes=classes,
            device=0,workers=0,plots=True,project=str(OUT),name=label)
    report['models'].append({'name':label,'weights':str(weights),'weight_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
                             'metrics':metrics.results_dict,'per_class':metrics.summary()})
    (OUT/'baseline.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
best=max(report['models'],key=lambda m:m['metrics']['metrics/mAP50-95(B)'])
report['chosen_initial_weights']=best['weights']
(OUT/'baseline.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
(ROOT/'reports/latest_randomized_baseline_path.txt').write_text(str(OUT),encoding='utf-8')
print(json.dumps({'report_dir':str(OUT),'chosen':best['name'],'weights':best['weights'],
 'metrics':{m['name']:m['metrics'] for m in report['models']}},ensure_ascii=False,indent=2))