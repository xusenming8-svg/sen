"""Inventory existing project evidence without stopping training or duplicating datasets/weights."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json, hashlib, html, os
from collections import Counter
from urllib.parse import quote
R=Path(__file__).resolve().parents[1]; E=R/'evidence'
now=datetime.now(ZoneInfo('America/Tijuana')); stamp=now.strftime('%Y%m%d_%H%M%S')
A=E/'audits'/stamp; A.mkdir(parents=True,exist_ok=False)
# Existing source artifacts; avoid enumerating thousands of raw images already in per-image manifests.
files=set(p for p in E.rglob('*') if p.is_file() and A not in p.parents)
for name in ['runs','reports','verification','control','scripts','models']:
 for p in (R/name).rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:files.add(p)
for p in R.iterdir():
 if p.is_file():files.add(p)
for name in ['traffic6','traffic6_random5000_v1','custom10']:
 for p in (R/'datasets'/name).glob('*'):
  if p.is_file():files.add(p)
records=[]
for p in sorted(files,key=lambda p:str(p)):
 try:
  s=p.stat(); item={'path':p.relative_to(R).as_posix(),'bytes_at_inspection':s.st_size,'modified_at':datetime.fromtimestamp(s.st_mtime,ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')}
  # Do not read large/growing logs or checkpoints merely to make a catalog.
  if s.st_size<=2_000_000 and p.suffix.lower() not in {'.pt','.bin','.log'}:
   try:item['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
   except OSError as exc:item['hash_read_error']=f'{type(exc).__name__}: {exc}'
  records.append(item)
 except FileNotFoundError:pass
journal=[json.loads(x) for x in (E/'operations.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
runs=sorted(p.name for p in (R/'runs/train').iterdir() if p.is_dir())
counts=Counter(x['path'].split('/')[1] if x['path'].startswith('evidence/') and '/' in x['path'][9:] else x['path'].split('/')[0] for x in records)
old_n=sum(1 for x in (E/'coco600_image_sources.jsonl').read_text(encoding='utf-8').splitlines() if x.strip())
new_n=sum(1 for x in (R/'datasets/traffic6_random5000_v1/image_sources.jsonl').read_text(encoding='utf-8').splitlines() if x.strip())
snapshots=sum(1 for p in (E/'step_snapshots').iterdir() if p.is_dir())
raw_screenshot=E/'original_records/user_training_finished.png'
manifest={'inspected_at':now.isoformat(timespec='seconds'),'operator':'Codex AI assistant','scope':'Existing evidence plus run/report/control/check/source/model files and dataset metadata. Raw dataset images/labels have separate per-image source manifests; this is an inventory, not a full duplicate or independently verified backup. Mutable files may continue changing during training.','artifact_count':len(records),'journal_entries_before_this_audit':len(journal),'source_image_records':{'original':old_n,'randomized':new_n},'training_runs':runs,'step_snapshot_folders':snapshots,'screenshots_folder_files':sum(1 for p in (E/'screenshots').rglob('*') if p.is_file()),'files':records}
(A/'artifact_inventory.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 全部证据汇总', '',f'核对时间：{now:%Y-%m-%d %H:%M:%S %Z}；实际核对操作者：Codex AI 辅助工具。','',f'物理保存位置：`{E}`。原 C 盘 outputs 是指向 D 盘的兼容入口，不是另一份独立备份。','',f'本次清单列出 {len(records)} 个现有文件（含历史副本），{len(runs)} 个训练任务，{len(journal)} 条已追加操作记录、{snapshots} 个逐次快照文件夹。数目是此次核对前截面，之后训练和留证会继续增长。','', '| 材料 | 打开入口 |', '|---|---|']
items=[('逐项查看／截图：29步导航','00_截图导航.html'),('实际采用的模型、软件、教程与官方来源','01_实际用到的来源链接.md'),('从零搭建事实，以及没有完成的事项','02_搭建过程事实.md'),('49个软件包版本、来源及随包许可','软件完整清单.md'),(f'旧数据 {old_n} 张图片逐图来源与许可','600张图逐图来源.md'),(f'新数据 {new_n} 张逐图来源、许可、SHA256','../datasets/traffic6_random5000_v1/image_sources.jsonl'),('新数据抽样、种子、分割及下载来源','../datasets/traffic6_random5000_v1/manifest.json'),('新数据完整性与重复检查','../datasets/traffic6_random5000_v1/integrity_check.json'),('官方规则与许可原文清单','source_document_manifest.json'),('AI辅助范围、真实性与证据缺口','04_AI辅助与过程真实性.md'),('制作与改良索引','07_改良过程总索引.md'),('简单进步对照：保留全部轮次与波动','训练进步对照.md'),('历次曲线、进步表和日志快照','训练曲线日志索引.md'),('逐次操作日志：时间、工具、变更、验证及失败','operations.jsonl'),('真实训练完成截图（用户提供）','original_records/user_training_finished.png'),('C到D迁移：逐文件校验','migration_copy_verification.json'),('停止功能实测输出','stop_button_after_migration.log'),('新随机数据准备实际输出','randomized_data_preparation_20261116.log'),('新验证集起始模型评估实际输出','randomized_baseline_20261116.log')]
items += [('当前有界改进试验','当前改进试验.md'),('过拟合复盘与改进','../训练策略改进_过拟合处理.md')]
missing=[]
for label,target in items:
 if not (E/target).exists():missing.append(target)
 lines.append(f'| {label} | [{Path(target).name}]({quote(target,safe="/._-")}) |')
lines+=['','## 六次训练任务原件','', '每个目录保留实际存在的配置、CSV、曲线、权重；失败或退步任务也保留。完整恢复点在控制目录；没有声称每轮都永久保留一份完整权重。','']
for name in runs:
 base=R/'runs/train'/name
 for leaf in ['args.yaml','results.csv']:
  if (base/leaf).exists():lines.append(f'- {name}：[ {leaf} ]({quote("../runs/train/"+name+"/"+leaf,safe="/._-")})')
lines+=['','## 操作时间线（已有追加日志）','']
for x in journal:lines.append(f'- {x["recorded_at"]}：{x["summary"]}')
lines+=['','## 如实说明的缺口','', '- screenshots 文件夹目前没有截图文件。用户提供的训练完成原图在 original_records；不能说所有步骤都有照片。','- 最初安装过程没有完整本地截图或安装终端逐字日志。原始输出可在实际聊天中核对；后续重做只能标注当日复现。','- operations.jsonl 是操作摘要，快照是当时文件副本，均不是完整聊天导出。本次没有生成完整聊天备份；重要提示词与对话仍需保留原聊天。','- 曲线来自真实CSV程序绘制，汇总文字由AI辅助生成；它们不是原始屏幕截图或学生本人实验记录。','- 当前是同一块D盘上的归档，不是独立磁盘备份。','- 自采道路数据、细杆／电动车专项训练、独立实际道路评估、雷达融合尚未完成。','', f'[此次全部文件清单 JSON](audits/{stamp}/artifact_inventory.json)；[可逐个点击的全部文件 HTML](08_全部证据汇总.html)。','', '此清单不删除、覆盖旧实验，不暂停训练。']
md='\n'.join(lines)+'\n'
(A/'全部证据汇总.md').write_text(md,encoding='utf-8')
# Keep prior versions if this overview is rebuilt later.
for name in ['08_全部证据汇总.md','08_全部证据汇总.html']:
 p=E/name
 if p.exists():(A/('previous_'+name)).write_bytes(p.read_bytes())
(E/'08_全部证据汇总.md').write_text(md,encoding='utf-8')
parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>全部证据汇总</title><style>body{max-width:1100px;margin:30px auto;padding:0 20px;font:16px/1.7 system-ui;color:#222}a{color:#1459ad}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}summary{cursor:pointer;font-weight:600}li{overflow-wrap:anywhere}</style><h1>全部证据汇总</h1>',f'<p>核对时间：{now:%Y-%m-%d %H:%M:%S %Z}。{len(records)} 个文件（含历史副本）；{len(runs)}个训练任务。文件实际在 D 盘，C 盘入口是兼容链接。</p>','<p><strong>证据缺口：</strong>截图文件夹为空；已保存用户提供的原训练截图。早期安装没有完整截图或本地逐字日志。没有补造截图；本清单和操作摘要不等于完整聊天备份。</p><table><tr><th>材料</th><th>打开</th></tr>']
for label,target in items:parts.append(f'<tr><td>{html.escape(label)}</td><td><a href="{quote(target,safe="/._-")}">{html.escape(Path(target).name)}</a></td></tr>')
parts.append('</table><h2>全部文件：按目录展开</h2><p>大型原始图片及标签不在此重复枚举；逐图来源入口已在上表提供。文件大小、时间为核对时截面，训练中的文件仍会增长。</p>')
groups={}
for x in records:
 group=x['path'].split('/')[0]
 if group=='evidence':group='evidence/'+(x['path'].split('/')[1] if len(x['path'].split('/'))>2 else '根目录')
 groups.setdefault(group,[]).append(x)
for g,rs in sorted(groups.items()):
 parts.append(f'<details><summary>{html.escape(g)}：{len(rs)} 个文件</summary><ul>')
 for x in rs:
  href=quote('../'+x['path'],safe='/._-')
  parts.append(f'<li><a href="{href}">{html.escape(x["path"])}</a> — {x["bytes_at_inspection"]:,} bytes</li>')
 parts.append('</ul></details>')
parts+=['<p>AI辅助技术清单；正式提交内容由学生自行核对撰写。真实日志、旧图和失败实验保留。</p></html>']
h='\n'.join(parts)
(E/'08_全部证据汇总.html').write_text(h,encoding='utf-8');(A/'全部证据汇总.html').write_text(h,encoding='utf-8')
# Archived copies require their own relative base so their links remain usable.
for name in ['全部证据汇总.md','全部证据汇总.html']:
 p=A/name
 if p.suffix=='.html':p.write_text(p.read_text(encoding='utf-8').replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../../">'),encoding='utf-8')
# Markdown archive links are designed for the live evidence-root overview; make that explicit.
(A/'全部证据汇总.md').write_text('此为归档副本；可点击入口位于 [当前总汇](../../08_全部证据汇总.md)。以下保留生成时原文。\n\n'+md,encoding='utf-8')
checks={'checked_at':now.isoformat(),'listed_artifacts_exist':all((R/x['path']).exists() for x in records),'summary_entry_targets_missing':missing,'training_interrupted':False,'artifact_count':len(records)}
(A/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
if missing:raise RuntimeError(str(missing))
print(json.dumps({'audit_dir':str(A),'files':len(records),'runs':len(runs),'journal_entries':len(journal),'snapshots':snapshots,'old_image_sources':old_n,'new_image_sources':new_n,'verification':checks},ensure_ascii=False))
