"""Inventory actual local artifacts. Generated inventory is not a student-authored bibliography."""
from collections import Counter
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent.parent
OUT = ROOT / 'evidence'
OUT.mkdir(exist_ok=True)
NOW = datetime.now(ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024*1024):
            sha.update(chunk)
    return sha.hexdigest()

inventory = []
for dist in sorted(distributions(), key=lambda d:d.metadata['Name'].lower()):
    name, version = dist.metadata['Name'], dist.version
    slug = re.sub(r'[^a-zA-Z0-9._-]', '_', name+'-'+version)
    entry = {'name':name,'version':version,'metadata_license':dist.metadata.get('License-Expression') or dist.metadata.get('License'),
             'project_urls':dist.metadata.get_all('Project-URL') or [],
             'homepage':dist.metadata.get('Home-page'), 'pypi':f'https://pypi.org/project/{name}/{version}/',
             'local_licenses':[]}
    for file in dist.files or []:
        basename = Path(str(file)).name.lower()
        if not (basename.startswith(('license','licence','notice','copying')) or '/licenses/' in str(file).lower()):
            continue
        source = Path(dist.locate_file(file))
        if not source.is_file():
            continue
        # Flatten safe names; never resolve distribution paths as output paths.
        target = OUT/'licenses'/'installed'/slug/re.sub(r'[^a-zA-Z0-9._-]', '_', str(file))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
        entry['local_licenses'].append(str(target.relative_to(OUT)).replace('\\','/'))
    inventory.append(entry)
dump(OUT/'software_inventory.json', {'captured_at':NOW, 'scope':'All distributions in project venv; includes tools, direct and transitive dependencies. No claim that every installed package was directly imported.', 'packages':inventory})
rows = ['# 本机软件完整清单', '', '这是实际虚拟环境的元数据与许可文件清单，不是参赛用的最终参考文献。', '', '| 软件 | 安装版本 | 项目页面 | 本地许可 |', '|---|---|---|---|']
for item in inventory:
    licenses = item['local_licenses']
    label = f'[{len(licenses)} 个文件]({licenses[0]})' if licenses else '元数据未包含许可文件，需按项目页补核'
    rows.append(f'| {item["name"]} | {item["version"]} | [PyPI]({item["pypi"]}) | {label} |')
(OUT/'软件完整清单.md').write_text('\n'.join(rows),encoding='utf-8')

manifest = json.loads((ROOT/'datasets/traffic6/manifest.json').read_text())
image_rows, license_counts = [], Counter()
with zipfile.ZipFile(BASE/'work/downloads/annotations_trainval2017.zip') as archive:
    for split in ('train','val'):
        original = json.loads(archive.read(f'annotations/instances_{split}2017.json'))
        licenses = {l['id']:l for l in original['licenses']}
        selected = set(manifest['splits'][split]['coco_image_ids'])
        for info in original['images']:
            if info['id'] not in selected:
                continue
            lic = licenses.get(info.get('license'), {})
            source = ROOT/'datasets/traffic6/images'/split/info['file_name']
            row = {'split':split,'coco_image_id':info['id'],'file':str(source.relative_to(ROOT)).replace('\\','/'),
                   'coco_url':info.get('coco_url'), 'downloaded_from':f'https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{info["file_name"]}',
                   'original_photo_page':info.get('flickr_url'), 'license_metadata':lic,
                   'sha256':digest(source), 'attribution_status':'Original photographer name is not in COCO metadata; verify on photo source before public display/reuse.'}
            image_rows.append(row)
            license_counts[lic.get('name','UNSPECIFIED')] += 1
        del original
assert len(image_rows)==600
(OUT/'coco600_image_sources.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in image_rows)+'\n',encoding='utf-8')
dump(OUT/'image_license_summary.json', {'source':'COCO original image metadata', 'license_counts':dict(license_counts),
    'warning':'Annotation license does not license the photos. Metadata is a traceability record, not rights clearance or a guarantee of current Flickr author/license status.'})
rows = ['# 600 张训练/验证图逐图来源', '', '照片作者姓名需你在原始照片页面核对。不要把 COCO 标注的 CC BY 4.0 当作所有图片的统一许可。', '', '| 集合 | 图 ID | 原图页面 | 元数据中的许可 |', '|---|---|---|---|']
for r in image_rows:
    lic=r['license_metadata']; photo=r['original_photo_page']
    rows.append(f'| {r["split"]} | {r["coco_image_id"]} | [原图]({photo}) | [{lic.get("name","待核实")}]({lic.get("url","")}) |')
(OUT/'600张图逐图来源.md').write_text('\n'.join(rows),encoding='utf-8')

# Preserve available original artifacts now. No fabricated installation logs or old screenshots.
snap = OUT/'original_records'/('snapshot_'+datetime.now(ZoneInfo('America/Tijuana')).strftime('%Y%m%d_%H%M%S'))
for name in ['roadguard.py','prepare_coco.py','pole_demo.py','setup.ps1','requirements.txt','requirements-pole.txt','requirements-lock.txt','datasets/traffic6/data.yaml','datasets/traffic6/manifest.json']:
    source=ROOT/name; dest=snap/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,dest)
for run in sorted((ROOT/'runs/train').glob('*')):
    if not run.is_dir(): continue
    for source in run.iterdir():
        if source.is_file() and source.suffix.lower() in {'.yaml','.csv','.png','.jpg'}:
            dest=snap/'runs/train'/run.name/source.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest)
for file in ['environment.json','functional_checks.json','last_dataset_check.json','smoke_check_metrics.json']:
    source=ROOT/'verification'/file
    if source.exists():
        dest=snap/'verification'/file; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)

assets = []
urls = {'yolo26n.pt':'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt',
        'yolo26s.pt':'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt',
        'yolo11n.pt':'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt',
        'bus.jpg':'https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg'}
for source in list((ROOT/'models').rglob('*'))+[ROOT/'datasets/bus.jpg']+list((ROOT/'runs/train').glob('*/weights/best.pt')):
    if source.is_file():
        assets.append({'file':str(source.relative_to(ROOT)).replace('\\','/'),'bytes':source.stat().st_size,
                       'sha256':digest(source),'download_url':urls.get(source.name),
                       'note':'For SegFormer revision/source see models/segformer-cityscapes-b0/source.json; generated best.pt uses corresponding run args.yaml.'})
dump(OUT/'artifact_hashes.json', {'captured_at':NOW,'assets':assets})
dump(OUT/'capture_manifest.json', {'captured_at':NOW,'timezone':'America/Tijuana', 'software_packages':len(inventory),
    'coco_images':len(image_rows),'license_counts':dict(license_counts),
    'note':'Snapshots prove files available at capture time; modification dates and hashes are not independent proof of authorship or original creation time. Initial installation terminal output remains in Codex chat, not a complete local installer log.'})
print(json.dumps({'captured_at':NOW,'packages':len(inventory),'images':len(image_rows),'licenses':dict(license_counts)},ensure_ascii=False,indent=2))
