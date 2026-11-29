from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
print('EVIDENCE REVIEW / CURRENT FILES -- this is a replay, not the original installation log.\n')
print('Run archives:')
for run in sorted((ROOT/'runs/train').glob('*')):
    file=run/'results.csv'
    if not file.exists():continue
    with file.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows:continue
    best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
    print(f'  {run.name}: {len(rows)} recorded epochs; best CSV epoch={best["epoch"]}; '
          f'mAP50={float(best["metrics/mAP50(B)"]):.4f}; mAP50-95={float(best["metrics/mAP50-95(B)"]):.4f}')
    print(f'  {run}')
file=ROOT/'reports/model_comparison.json'
if file.exists():
    try:
        report=json.loads(file.read_text(encoding='utf-8'))
        print('\nSame-image comparison (COCO subset, not independent real-world test):')
        for m in report['models']:
            v=m['metrics']; print(f'  {m["name"]}: mAP50={v["metrics/mAP50(B)"]:.4f}, mAP50-95={v["metrics/mAP50-95(B)"]:.4f}')
    except json.JSONDecodeError:
        print('Comparison report is being updated; inspect after completion.')
print('\nEvidence folder:',ROOT/'evidence')
