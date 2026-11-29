"""Create a timestamped technical diary from real completed training rows, without interrupting training."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from html import escape
import csv,hashlib,io,json,math,os,shutil,uuid
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
now=datetime.now(ZoneInfo('America/Tijuana'))
control=ROOT/'control/background_training'
state=json.loads((control/'state.json').read_text())
run=Path(state['run_dir'])
raw=(run/'results.csv').read_bytes()
text=raw.decode('utf-8-sig')
if text and not text.endswith('\n'):text=text[:text.rfind('\n')+1]
reader=csv.DictReader(io.StringIO(text));fields=reader.fieldnames
rows=[]
for row in reader:
    try:
        if None in row or any(row.get(k) is None for k in fields):continue
        if not all(math.isfinite(float(row[k])) for k in fields):continue
        rows.append(row)
    except (ValueError,TypeError):continue
if not rows:raise RuntimeError('No completed numeric training rows')
folder=ROOT/'evidence/training_diary'/(now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
folder.mkdir(parents=True)
(folder/'results_raw.csv').write_bytes(raw)
with (folder/'results_completed.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(folder/'state_snapshot.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(run/'args.yaml',folder/'args.yaml')
baseline_path=Path((ROOT/'reports/latest_randomized_baseline_path.txt').read_text())/'baseline.json'
baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
shutil.copy2(baseline_path,folder/'baseline.json')
metric='metrics/mAP50-95(B)'
best=max(rows,key=lambda r:float(r[metric]));latest=rows[-1];first=rows[0]
initial=max(baseline['models'],key=lambda m:m['metrics'][metric])
base=initial['metrics'][metric]
report={'recorded_at':now.isoformat(timespec='seconds'),'operator':'Codex AI assistant',
 'source_run':str(run),'state_at_capture':state,'completed_rows_plotted':len(rows),'first':first,'best':best,'latest':latest,
 'initial_baseline':initial,'best_minus_initial_map50_95':float(best[metric])-base,
 'source_csv_sha256':hashlib.sha256(raw).hexdigest(),'dataset':str(ROOT/'datasets/traffic6_random5000_v1'),
 'method':'Unsmooth raw completed epoch data. Training validation rows compared with prior standalone validation on the same 300 images; small precision/batch effects may exist. No extra concurrent GPU evaluation was run.',
 'limitations':['Only current local validation data, not independent deployment performance.','COCO was used in upstream pretraining.','P/R are toolkit statistics, not a fixed deployed alert-threshold test.','No pole/ebike-specific labels, radar or collision-warning evaluation.'],
 'authorship':'AI-assisted technical log and program-generated plots; not an independently written student notebook or submitted research conclusion.'}
(folder/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
x=[int(r['epoch']) for r in rows]
def values(key):return [float(r[key]) for r in rows]
fig,axes=plt.subplots(2,2,figsize=(12,8))
a=axes[0,0]
a.plot(x,values(metric),marker='o',markersize=3,label='Validation mAP50-95')
running=[];v=-1
for value in values(metric):v=max(v,value);running.append(v)
a.plot(x,running,linestyle=':',color='#15803d',label='Best so far')
a.axhline(base,color='#64748b',linestyle='--',label=f'Initial checkpoint baseline ({base:.4f})')
a.scatter([int(best['epoch'])],[float(best[metric])],color='#15803d',zorder=5)
a.set(title='Detection score (higher is better)',ylabel='mAP@0.5:0.95')
a=axes[0,1]
a.plot(x,values('metrics/precision(B)'),marker='o',markersize=3,label='Precision')
a.plot(x,values('metrics/recall(B)'),marker='o',markersize=3,label='Recall')
a.set(title='Precision and recall (toolkit operating points)',ylabel='Score')
for axis,kind in [(axes[1,0],'box'),(axes[1,1],'cls')]:
    axis.plot(x,values('train/'+kind+'_loss'),marker='o',markersize=3,label='Training')
    axis.plot(x,values('val/'+kind+'_loss'),marker='o',markersize=3,label='Validation')
    axis.set(title=('Box localization' if kind=='box' else 'Class prediction')+' loss (lower is better)',ylabel='Loss')
for axis in axes.flat:
    axis.set_xlabel('Completed epoch');axis.grid(alpha=.2);axis.legend(fontsize=8)
fig.suptitle('Randomized 5,000-image training: actual curve snapshot\n'+now.strftime('%Y-%m-%d %H:%M:%S %Z'),fontsize=14)
fig.text(.015,.012,'Source: actual run CSV; unsmoothed. AI-assisted code generated this plot; this is not a screenshot or a student-authored notebook.',fontsize=8)
fig.tight_layout(rect=(0,.035,1,.94))
fig.savefig(folder/'training_curves.png',dpi=160)
fig.savefig(folder/'training_curves.svg')
plt.close(fig)
md=f'''# 训练技术日志快照：{now.strftime('%Y-%m-%d %H:%M:%S %Z')}

这份日志由Codex辅助程序依据实际CSV生成，不替代学生本人实验记录或提交文字。训练没有中断。

- 截图/作图时状态：{state['status']}，正在第{state.get('current_epoch')}轮。
- 本图使用已完成的{len(rows)}轮，原始CSV及配置随此快照保存。
- 本轮最佳为第{best['epoch']}轮：mAP50-95={float(best[metric]):.5f}。
- 最新完成第{latest['epoch']}轮：mAP50-95={float(latest[metric]):.5f}。
- 训练起点在这300张验证图上的基线：{base:.5f}；目前最佳日志相对基线约{(float(best[metric])-base)*100:+.2f}个百分点。这是初步日志比较，非新一轮独立同精度复核。

![实际训练曲线](training_curves.png)

## 数据事实

| 阶段 | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
'''
for name,r in [('第一轮',first),('目前最佳轮',best),('最新完成轮',latest)]:
    md+='| '+name+' | '+' | '.join(f'{float(r[k]):.5f}' for k in ['metrics/mAP50(B)',metric,'metrics/precision(B)','metrics/recall(B)'])+' |\n'
md+='''
曲线未平滑。应一起看验证指标、训练/验证损失和P/R，单个波动不能证明改善或过拟合。验证集已经用于选模型，不是最终独立测试。保留的200张本地测试图片在此没有用于模型性能评估；COCO已被上游预训练使用，仍需真实安装视角的独立测试。

可以自己在实验记录本写下：观察到了什么、还不确定什么、你决定下一步怎么验证。不要把本段辅助说明冒充本人独立实验结论。
'''
(folder/'日志.md').write_text(md,encoding='utf-8')
html='<!doctype html><meta charset="utf-8"><title>Training curve diary</title><style>body{max-width:1150px;margin:30px auto;font:16px/1.7 Microsoft YaHei, sans-serif;color:#1c3044}img{width:100%}pre{white-space:pre-wrap;background:#f4f6f8;padding:18px}</style><h1>训练曲线技术日志</h1><p>'+escape(now.isoformat(timespec='seconds'))+'</p><img src="training_curves.png"><p>实际CSV作图，未平滑。AI辅助技术记录，非学生本人实验记录。</p><p><a href="results_completed.csv">已完成轮数CSV</a> · <a href="summary.json">原始摘要</a> · <a href="日志.md">技术日志</a></p>'
(folder/'index.html').write_text(html,encoding='utf-8')
index=ROOT/'evidence/训练曲线日志索引.md'
if not index.exists():index.write_text('# 训练曲线日志（时间顺序追加）\n\n每次检查生成独立快照，旧曲线保留。以下为实际CSV生成的AI辅助技术日志。\n\n',encoding='utf-8')
relative=folder.relative_to(ROOT/'evidence').as_posix()
with index.open('a',encoding='utf-8') as f:
    f.write(f'- {now.strftime("%Y-%m-%d %H:%M:%S %Z")}：[曲线与日志]({relative}/index.html)，已完成{len(rows)}轮，最佳第{best["epoch"]}轮，mAP50-95={float(best[metric]):.5f}。\n')
(ROOT/'evidence/latest_training_diary_path.txt').write_text(str(folder),encoding='utf-8')
print(json.dumps({'folder':str(folder),'completed':len(rows),'current':state.get('current_epoch'),'best':best,'latest':latest,'baseline':base},ensure_ascii=False,indent=2))