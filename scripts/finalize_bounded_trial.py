"""Finish a single bounded trial and retain the incumbent unless all declared screening gates pass."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,json,subprocess,time,hashlib,shutil,math,sys,os
ROOT=Path(__file__).resolve().parents[1]

def now():return datetime.now(ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,p)

def screen(b,c,policy):
    reasons=[];keys=['metrics/mAP50-95(B)','metrics/recall(B)']
    for obj in [b,c]:
        if any(not math.isfinite(float(obj['metrics'][k])) for k in keys):return False,['non-finite score']
    if b['protocol']!=c['protocol'] or b['dataset_manifest_sha256']!=c['dataset_manifest_sha256']:reasons.append('evaluation protocol/dataset mismatch')
    gain=c['metrics'][keys[0]]-b['metrics'][keys[0]]
    if gain<policy['minimum_map_gain']:reasons.append(f'mAP gain {gain:.6f} below declared minimum {policy["minimum_map_gain"]}')
    if c['metrics'][keys[1]]<b['metrics'][keys[1]]-policy['max_overall_recall_drop']:reasons.append('overall recall fell beyond guardrail')
    old={x['Class']:x for x in b['per_class']};new={x['Class']:x for x in c['per_class']}
    if set(old)!=set(new) or len(old)!=6:reasons.append('six-class comparison incomplete')
    for name in old.keys()&new.keys():
        br=float(old[name]['Box-R']);cr=float(new[name]['Box-R'])
        if not math.isfinite(cr) or cr<br-policy['max_per_class_recall_drop']:reasons.append(f'{name} recall fell beyond guardrail')
    return not reasons,reasons

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audit',required=True);args=parser.parse_args();a=Path(args.audit).resolve()
    plan=load(a/'proposed_job.json');state_file=ROOT/'control/background_training/state.json';started=time.monotonic();stop_sent=False
    while True:
        state=load(state_file)
        if state.get('run_dir')!=plan['run_dir']:raise RuntimeError('Current control changed; will not evaluate a different experiment')
        write(a/'finalization_status.json',{'status':'waiting_for_training','updated_at':now(),'training_status':state.get('status'),'epoch_saved':state.get('epoch_saved',0)})
        if state.get('status') in {'finished','paused','failed'}:break
        if time.monotonic()-started>45*60 and not stop_sent:
            write(ROOT/'control/background_training/STOP.json',{'requested_at':now(),'reason':'bounded trial wall-clock budget'});stop_sent=True
        gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True)
        with (a/'monitor.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'checked_at':now(),'state':state,'gpu_csv':gpu.stdout.strip()},ensure_ascii=False)+'\n')
        time.sleep(20)
    if state['status']!='finished':
        write(a/'finalization_status.json',{'status':'not_evaluated','reason':state['status'],'updated_at':now(),'note':'Original best retained. No replacement or automatic restart.'});return
    checkpoint=Path(plan['run_dir'])/'weights/best.pt'
    write(a/'finalization_status.json',{'status':'evaluating_candidate','updated_at':now()})
    command=[sys.executable,str(ROOT/'scripts/evaluate_fixed_validation.py'),'--weights',str(checkpoint),'--label','bounded_pilot_best','--out',str(a/'candidate_evaluation')]
    with (a/'candidate_evaluation_actual.log').open('w',encoding='utf-8') as f:
        f.write('Actual command: '+subprocess.list2cmdline(command)+'\n');f.flush();subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
    b=load(a/'baseline_evaluation/evaluation.json');c=load(a/'candidate_evaluation/evaluation.json');policy=load(a/'acceptance_policy.json');accepted,reasons=screen(b,c,policy)
    result={'completed_at':now(),'status':'accepted_development_candidate' if accepted else 'incumbent_retained','accepted':accepted,'reasons':reasons,'baseline_map':b['metrics']['metrics/mAP50-95(B)'],'candidate_map':c['metrics']['metrics/mAP50-95(B)'],'gain':c['metrics']['metrics/mAP50-95(B)']-b['metrics']['metrics/mAP50-95(B)'],'policy':policy,'scope':'Local validation selection only, not road/safety/mobile validation. No test-split use.'}
    if accepted:
        folder=ROOT/'evidence/retained_best_candidates'/datetime.now(ZoneInfo('America/Tijuana')).strftime('%Y%m%d_%H%M%S');folder.mkdir(exist_ok=False)
        dst=folder/'best_local_validation.pt';shutil.copy2(checkpoint,dst)
        pointer={'weights':str(dst),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'evaluation':str(a/'candidate_evaluation/evaluation.json'),'selected_at':now(),'scope':result['scope']};write(folder/'metadata.json',pointer)
        old=ROOT/'evidence/current_development_candidate.json'
        if old.exists():shutil.copy2(old,a/'previous_development_candidate.json')
        write(old,pointer);result['retained_weights']=str(dst)
    else:result['retained_weights']=b['weights']
    write(a/'comparison_result.json',result)
    text=f'''# 有界改进试验结果

完成时间：{result['completed_at']}。AI辅助技术记录，原始配置、日志、权重和失败结果均保留。

| 同协议验证 | mAP50-95 |
|---|---:|
| 试验前保留的最佳模型 | {result['baseline_map']:.5f} |
| 本次微调候选 | {result['candidate_map']:.5f} |

差值：{result['gain']:+.6f}（{result['gain']*100:+.3f}个百分点）。筛选结果：{result['status']}。

理由：{'; '.join(reasons) if reasons else '达到预先声明的开发阶段筛选条件'}。

0.56146是此次独立FP32验证流程的起点，不能把它和旧训练日志0.55441之间的差值算作新进步。总体与逐类召回约束仅是初步筛选，不代表安全认证或未知道路性能保证。无测试集评估、无手机部署、无雷达融合。

保留权重：{result['retained_weights']}。
'''
    (a/'简单对照与结论.md').write_text(text,encoding='utf-8')
    index=ROOT/'evidence/训练曲线日志索引.md'
    with index.open('a',encoding='utf-8') as f:f.write(f'\n- {now()}：[有界改进对照](bounded_improvements/{a.name}/简单对照与结论.md)，{result["status"]}。\n')
    with (ROOT/'evidence/07_改良过程总索引.md').open('a',encoding='utf-8') as f:f.write(f'\n- {now()}：[有界试验最终对照](bounded_improvements/{a.name}/简单对照与结论.md)，原模型与候选采用同协议验证，未通过即保留原模型。\n')
    record=[sys.executable,str(ROOT/'scripts/record_step.py'),'--kind','bounded_trial_completed','--summary',f'有界微调完成；相同300验证图/960/batch2/FP32协议，原最佳{result["baseline_map"]:.6f}，候选{result["candidate_map"]:.6f}；{result["status"]}。理由：{reasons}。保留所有配置、真实日志/逐轮CSV、验证原件和权重；未使用测试集、未自动重启或部署。']
    with (a/'final_record_step_actual.log').open('w',encoding='utf-8') as f:subprocess.run(record,stdout=f,stderr=subprocess.STDOUT,check=True)
    write(a/'finalization_status.json',{'status':'complete','updated_at':now(),'result':str(a/'comparison_result.json')})
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        for i,arg in enumerate(sys.argv):
            if arg=='--audit' and i+1<len(sys.argv):
                write(Path(sys.argv[i+1])/'finalization_status.json',{'status':'failed','updated_at':now(),'error':traceback.format_exc(),'original_best_retained':True})
        raise
