"""Evaluate local six-class checkpoints under one fixed validation-only protocol."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,json,hashlib,sys,importlib.metadata
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True);p.add_argument('--label',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT));from roadguard import configure
    configure();from ultralytics import YOLO
    data=ROOT/'datasets/traffic6_random5000_v1/data.yaml';w=Path(a.weights)
    protocol={'split':'val','imgsz':960,'batch':2,'conf':.001,'iou':.7,'half':False,'device':'0','workers':0,'plots':False,'max_det':300}
    report={'started_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(),'label':a.label,'weights':str(w),'weight_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'data':str(data),'dataset_manifest_sha256':hashlib.sha256((data.parent/'manifest.json').read_bytes()).hexdigest(),'protocol':protocol,'versions':{n:importlib.metadata.version(n) for n in ['ultralytics','torch']},'scope':'Fixed300 local validation images, all six classes. No test-split evaluation or road performance claim. Upstream pretraining used COCO.'}
    (out/'evaluation_started.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    m=YOLO(str(w));v=m.val(data=str(data),project=str(out),name='validation',**protocol)
    report.update(completed_at=datetime.now(ZoneInfo('America/Tijuana')).isoformat(),metrics={k:float(x) for k,x in v.results_dict.items()},per_class=v.summary())
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
    print(json.dumps({'label':a.label,'metrics':report['metrics'],'report':str(out/'evaluation.json')},ensure_ascii=False))
if __name__=='__main__':main()
