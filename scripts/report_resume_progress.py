from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from roadguard import configure
configure()
from ultralytics import YOLO
import yaml
stamp=datetime.now(ZoneInfo('America/Tijuana')).strftime('%Y%m%d_%H%M%S')
out=ROOT/'reports'/('resume_progress_'+stamp)
out.mkdir()
run=ROOT/'runs/train/traffic6_s960_background'
rows=list(csv.DictReader((run/'results.csv').open()))
best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
report={'recorded_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(), 'completed_epochs':len(rows),
 'first_epoch':rows[0],'best_csv_epoch':best,'latest_epoch':rows[-1],
 'protocol':{'imgsz':960,'batch':4,'conf':.001,'iou':.7,'images':100,'classes':['person','bicycle','car','motorcycle','bus','truck'],
 'note':'Same COCO images and six-class scope; pretrained 80-class numeric IDs explicitly mapped. This is not an independent real-world test.'},'models':[]}
base=YOLO(str(ROOT/'models/yolo26s.pt'))
names=yaml.safe_load((ROOT/'datasets/traffic6/data.yaml').read_text())['names']
ids=[next(k for k,v in base.names.items() if v==n) for n in names.values()]
eval80=ROOT.parent.parent/'work/evaluation_coco80'
for name,weights,folder,classes in [('original_s',ROOT/'models/yolo26s.pt',eval80,ids),('trained_s_best',run/'weights/best.pt',ROOT/'datasets/traffic6',None)]:
    cfg={'path':str(folder),'train':'images/val','val':'images/val','names':base.names} if classes else yaml.safe_load((folder/'data.yaml').read_text())
    cfg['path']=str(folder)
    config=out/(name+'.yaml');config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    digest=hashlib.sha256(weights.read_bytes()).hexdigest()
    metrics=YOLO(str(weights)).val(data=str(config),imgsz=960,batch=4,conf=.001,iou=.7,classes=classes,
      device=0,workers=0,plots=False,project=str(out),name=name)
    report['models'].append({'name':name,'weight':str(weights),'weight_sha256':digest,'metrics':metrics.results_dict,'per_class':metrics.summary()})
    (out/'progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
summary={m['name']:m['metrics'] for m in report['models']}
print(json.dumps({'output':str(out),'epochs':len(rows),'best_csv_epoch':best,'latest':rows[-1],'comparison':summary},ensure_ascii=False,indent=2))
(ROOT/'reports/latest_resume_progress_path.txt').write_text(str(out),encoding='utf-8')