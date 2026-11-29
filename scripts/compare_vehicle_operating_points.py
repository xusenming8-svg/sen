"""Development-only fixed-threshold detection comparison. No training or test-split evaluation."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,json,hashlib,gc,time,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
NAMES=['person','bicycle','car','motorcycle','bus','truck']
THRESHOLDS=[.05,.10,.25,.50]

def counts(pred,gt,threshold):
    pred=sorted((p for p in pred if p['confidence']>=threshold),key=lambda p:p['confidence'],reverse=True)
    tp=[0]*6;fp=[0]*6;fn=[0]*6;used=set()
    for p in pred:
        box=np.asarray(p['xyxy']);best=-1.;index=None
        for j,g in enumerate(gt):
            if j in used or g['class_id']!=p['class_id']:continue
            other=np.asarray(g['xyxy']);wh=np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2]));inter=float(np.prod(wh));union=float(np.prod(np.maximum(0,box[2:]-box[:2]))+np.prod(np.maximum(0,other[2:]-other[:2]))-inter)
            iou=inter/union if union>0 else 0
            if iou>best:best=iou;index=j
        if index is not None and best>=.5:tp[p['class_id']]+=1;used.add(index)
        else:fp[p['class_id']]+=1
    for j,g in enumerate(gt):
        if j not in used:fn[g['class_id']]+=1
    return tp,fp,fn

def main():
    stamp=datetime.now(ZoneInfo('America/Tijuana')).strftime('%Y%m%d_%H%M%S');out=ROOT/'evidence/vehicle_readiness'/stamp;out.mkdir(parents=True,exist_ok=False)
    (ROOT/'evidence/latest_vehicle_readiness_path.txt').write_text(str(out),encoding='utf-8')
    b={'class_id':2,'xyxy':[0,0,10,10]};p={'class_id':2,'xyxy':[0,0,10,10],'confidence':.9}
    assert counts([p,p],[b],.25)[0][2]==1 and counts([p,p],[b],.25)[1][2]==1
    assert counts([],[b],.25)[2][2]==1
    assert counts([dict(p,class_id=4)],[b],.25)[1][4]==1
    assert counts([dict(p,confidence=.1)],[b],.25)[2][2]==1
    (out/'matching_software_checks.json').write_text(json.dumps({'passed':True,'scope':'Synthetic matcher checks only; not sensor/model experiments.','cases':['one GT cannot match two predictions','missing prediction is FN','wrong class is FP plus FN','confidence cutoff applied']},indent=2),encoding='utf-8')
    sys.path.insert(0,str(ROOT));from roadguard import configure
    configure();from ultralytics import YOLO
    import torch
    data=ROOT/'datasets/traffic6_random5000_v1';images=sorted((data/'images/val').glob('*.jpg'));assert len(images)==300
    trial=Path((ROOT/'evidence/latest_bounded_improvement_path.txt').read_text(encoding='utf-8'));baseline=json.loads((trial/'baseline_evaluation/evaluation.json').read_text(encoding='utf-8'))
    candidates=[('original_s',ROOT/'models/yolo26s.pt'),('retained_best',Path(baseline['weights'])),('bounded_pilot',Path(json.loads((ROOT/'control/background_training/state.json').read_text(encoding='utf-8'))['best_weights']))]
    report={'started_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(),'operator':'Codex AI assistant','dataset':'Existing300 local development validation images, not independent roads; upstream pretraining included COCO','dataset_manifest_sha256':hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),'protocol':{'input_sizes':[640,960],'thresholds':THRESHOLDS,'match_iou':.5,'matching':'Confidence descending, same-class greedy match to highest IoU unmatched GT','batch':2,'rect':False,'half':False,'minimum_prediction_conf':.01,'max_det':300,'iou_nms':.7,'class_scope':NAMES},'models':[]}
    for label,weights in candidates:
        model=YOLO(str(weights));mapping={int(k):NAMES.index(v) for k,v in model.names.items() if v in NAMES};assert len(mapping)==6
        for size in [640,960]:
            totals={str(t):{'tp':[0]*6,'fp':[0]*6,'fn':[0]*6} for t in THRESHOLDS};speeds=[];start=time.perf_counter();image_count=0
            destination=out/f'{label}_{size}_predictions.jsonl'
            with destination.open('w',encoding='utf-8') as f:
                for result in model.predict(source=str(data/'images/val'),stream=True,device=0,imgsz=size,batch=2,rect=False,half=False,conf=.01,iou=.7,max_det=300,classes=list(mapping),verbose=False,save=False):
                    assert model.predictor.dataset.bs==2, 'Actual loader batch differs from declared batch2'
                    image_count+=1;h,w=result.orig_shape;gt=[]
                    for line in (data/'labels/val'/(Path(result.path).stem+'.txt')).read_text(encoding='utf-8').splitlines():
                        c,cx,cy,bw,bh=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]})
                    pred=[]
                    for box in result.boxes:
                        pred.append({'class_id':mapping[int(box.cls.item())],'confidence':float(box.conf.item()),'xyxy':[float(v) for v in box.xyxy[0].tolist()]})
                    f.write(json.dumps({'image':Path(result.path).name,'original_shape':list(result.orig_shape),'ground_truth':gt,'predictions':pred,'speed_ms':result.speed})+'\n');speeds.append(result.speed)
                    for threshold in THRESHOLDS:
                        tp,fp,fn=counts(pred,gt,threshold);agg=totals[str(threshold)]
                        for k,arr in [('tp',tp),('fp',fp),('fn',fn)]:agg[k]=[x+y for x,y in zip(agg[k],arr)]
            assert image_count==300
            rows=[]
            for threshold in THRESHOLDS:
                x=totals[str(threshold)]
                for k,name in enumerate(NAMES):
                    tp,fp,fn=x['tp'][k],x['fp'][k],x['fn'][k]
                    rows.append({'confidence':threshold,'class':name,'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None})
            item={'name':label,'weights':str(weights),'weight_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'input_size':size,'images':image_count,'counts':rows,'average_stage_ms':{k:float(np.mean([s[k] for s in speeds])) for k in ['preprocess','inference','postprocess']},'wall_seconds_including_python_matching_and_evidence_io':time.perf_counter()-start,'timing_scope':'RTX4060Ti batch2 development prediction, not phone or end-to-end alert latency. Matching/evidence IO also runs in this process.'}
            report['models'].append(item);(out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'model':label,'input':size,'vehicle_counts_conf025':[x for x in rows if x['confidence']==.25 and x['class'] in ['car','bus']],'mean_inference_ms':item['average_stage_ms']['inference']},ensure_ascii=False),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    report['completed_at']=datetime.now(ZoneInfo('America/Tijuana')).isoformat();(out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 汽车/公交固定阈值对照','',f'完成时间：{report["completed_at"]}。AI辅助真实开发集评估；没有训练或使用测试集。','', '同300张开发验证图，三个模型都只比较同一六类。默认示例conf0.25、匹配IoU0.5，方形输入。不是实际道路准确率，不能把总体mAP直接当成功率。','', '| 模型 | 输入 | 类别 | 检出目标TP | 漏检FN | 误报框FP | 召回 |','|---|---:|---|---:|---:|---:|---:|']
    for m in report['models']:
        for x in m['counts']:
            if x['confidence']==.25 and x['class'] in ['car','bus']:lines.append(f'| {m["name"]} | {m["input_size"]} | {x["class"]} | {x["tp"]} | {x["fn"]} | {x["fp"]} | {x["recall"]:.1%} |')
    lines+=['', '0.05/0.10/0.50等阈值结果见comparison.json。调低阈值增加候选检出也可能增加误报，阈值选择须在开发集完成，最终独立道路盲测不能用来反复调参。','', '原始模型能输出80类，微调模型只保留六类；这里按共同六类过滤，不能据此评价其它74类。匹配算法已记录并用人工构造例子检查。没有按最好看的图片挑样本，包含全部300张及30张目标负样本。','', '图像许可和原作者元数据仍在数据集image_sources.jsonl；原预测框/GT/速度逐图JSONL保留。速度是当前电脑端图像预测，不代表手机或头盔传输后的总延迟。','', '此次不自动替换模型或启动训练；分项任务权衡须结合误报、距离、告警延迟和独立场景验证。']
    (out/'简单对照.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
