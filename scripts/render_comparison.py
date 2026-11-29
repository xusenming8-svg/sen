"""Render raw technical comparison outputs. Not a student-written project conclusion."""
from pathlib import Path
import csv
import json
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'reports/model_comparison.json').read_text())
names={'pretrained_n':'原始 YOLO26n','user_21epoch_best':'用户原 21 轮任务最佳权重',
       'pretrained_s':'原始 YOLO26s','traffic6_low_lr_pilot':'低学习率试验（保留的失败对照）',
       'traffic6_gentle_pilot':'调整学习率与 bias 预热后的权重'}
rows=['# 同一验证集的原始对照数值','',
      '这是一份程序生成的技术记录，不是参赛结论。请学生自己核对原始配置与日志、解释结果。',
      '', '| 模型／任务 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |',
      '|---|---:|---:|---:|---:|']
for model in report['models']:
    v=model['metrics']
    values=[v[k] for k in ['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']]
    rows.append('| '+names[model['name']]+' | '+' | '.join(f'{x:.4f}' for x in values)+' |')
rows.extend(['','条件：相同的 100 张 COCO val2017 图片、599 个六类目标；640、batch=4、conf=0.001、IoU=0.7；80 类／6 类 ID 显式映射。详见 `model_comparison.json` 和各任务原始目录。',
             '', '局限：COCO 是预训练使用过的数据，不是独立的真实盲人步行测试；图中没有 pole、ebike 专用真值。P/R 为该工具统计方式，不能当作已部署报警阈值下的真实性能。各模型数值只在此协议内比较。',
             '', '训练时逐轮验证的 CSV、训练结束时最佳权重的验证、这里的统一比较，可能因批尺寸、精度／模型融合等设置产生小幅差异。此表只使用统一比较 JSON；不要混合抄取不同表的最高数字。',
             '', '权重：温和微调结果在 `runs/train/traffic6_gentle_pilot/weights/best.pt`；原始 s 在 `models/yolo26s.pt`。这两者不应都称为自己训练出来的模型。'])
(ROOT/'reports/模型对照数值.md').write_text('\n'.join(rows),encoding='utf-8')
fig,ax=plt.subplots(figsize=(10,5.5))
for run,label in [('traffic6_50','User original run'),('traffic6_low_lr_pilot','Low LR trial'),('traffic6_gentle_pilot','Gentle fine-tuning trial')]:
    with (ROOT/'runs/train'/run/'results.csv').open() as f:data=list(csv.DictReader(f))
    ax.plot([int(r['epoch']) for r in data],[float(r['metrics/mAP50-95(B)']) for r in data],label=label,linewidth=1.8)
for model,label,color in [('pretrained_n','Original pretrained n','#475569'),('pretrained_s','Original pretrained s','#15803d')]:
    value=next(m['metrics']['metrics/mAP50-95(B)'] for m in report['models'] if m['name']==model)
    ax.axhline(value,label=label,linestyle='--',color=color,linewidth=1.5)
ax.set(title='Training CSV curves and pretrained reference checks',xlabel='Recorded epoch',ylabel='mAP@0.5:0.95 on COCO subset',ylim=(0.15,.65))
ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9)
fig.text(.01,.015,'Computed from actual run CSV / comparison JSON by AI-assisted code. Not a screenshot or unseen-world test.',fontsize=8)
fig.tight_layout(rect=(0,.04,1,1))
fig.savefig(ROOT/'reports/training_comparison.png',dpi=160)
plt.close(fig)
print('Rendered comparison table and actual-data plot')
