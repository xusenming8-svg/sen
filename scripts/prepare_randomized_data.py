"""Prepare a reproducible randomized, labelled COCO traffic dataset on D drive."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,random,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_coco import download,BUCKET,NAMES,COCO_IDS
from roadguard import inspect_data
import yaml
from PIL import Image
DATA=ROOT/'datasets/traffic6_random5000_v1'
CACHE=ROOT/'.cache/downloads/annotations_trainval2017.zip'
SEED=20261116
ALLOWED={4,5} # Original COCO metadata: Attribution and Attribution-ShareAlike.

def eligible(annotation,exclude):
    boxes=defaultdict(list);crowd=set()
    for b in annotation['annotations']:
        if b['category_id'] in COCO_IDS:
            boxes[b['image_id']].append(b)
            if b.get('iscrowd'):crowd.add(b['image_id'])
    images={i['id']:i for i in annotation['images'] if i.get('license') in ALLOWED and i['id'] not in exclude and i['id'] not in crowd}
    positives=[i for i in images if boxes.get(i)]
    negatives=[i for i in images if not boxes.get(i)]
    return images,boxes,positives,negatives

def balanced(ids,boxes,count,rng):
    pools={c:[] for c in COCO_IDS}
    for i in ids:
        for c in {b['category_id'] for b in boxes[i]}:pools[c].append(i)
    for pool in pools.values():rng.shuffle(pool)
    if any(not pool for pool in pools.values()):raise RuntimeError('A class is absent in a candidate pool')
    chosen=[];seen=set()
    while len(chosen)<count:
        changed=False
        for c in COCO_IDS:
            while pools[c] and pools[c][-1] in seen:pools[c].pop()
            if pools[c] and len(chosen)<count:
                i=pools[c].pop();chosen.append(i);seen.add(i);changed=True
        if not changed:raise RuntimeError(f'Only {len(chosen)} eligible positives for {count}')
    rng.shuffle(chosen)
    return chosen

def run():
    DATA.mkdir(parents=True,exist_ok=True)
    existing=ROOT/'datasets/traffic6/manifest.json'
    old=json.loads(existing.read_text())
    excluded={i for s in old['splits'].values() for i in s['coco_image_ids']}
    download(f'{BUCKET}/annotations/annotations_trainval2017.zip',CACHE)
    manifest={'created_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(),'source':'Official COCO 2017',
      'seed':SEED,'annotation_url':f'{BUCKET}/annotations/annotations_trainval2017.zip',
      'license_ids':sorted(ALLOWED),'excluded_previous_image_ids':sorted(excluded),
      'classes':dict(enumerate(NAMES)), 'sampling':'Seeded stratified random positive selection; 10% checked target-class negatives; fixed val/test partitions',
      'warning':'COCO was used in pretraining; validation/test are held out from local fine-tuning, not from upstream pretraining or a real-world deployment test. Photo attribution must still be verified on original source pages.', 'splits':{}}
    source_rows=[]
    for source_split in ['train','val']:
        print(f'Reading {source_split}2017 annotations...',flush=True)
        with zipfile.ZipFile(CACHE) as z:ann=json.loads(z.read(f'annotations/instances_{source_split}2017.json'))
        licenses={l['id']:l for l in ann['licenses']}
        images,boxes,positive,negative=eligible(ann,excluded)
        del ann
        print(f'{source_split}: {len(positive)} eligible positives, {len(negative)} eligible negatives',flush=True)
        rng=random.Random(SEED+(0 if source_split=='train' else 1))
        if source_split=='train':
            assignments={'train':balanced(positive,boxes,4500,rng)+rng.sample(negative,500)}
        else:
            rng.shuffle(positive);rng.shuffle(negative)
            pivot=round(len(positive)*.6)
            assignments={'val':balanced(positive[:pivot],boxes,270,rng)+negative[:30],
                         'test':balanced(positive[pivot:],boxes,180,rng)+negative[30:50]}
        for split,selected in assignments.items():
            rng.shuffle(selected)
            imgdir=DATA/'images'/split;labdir=DATA/'labels'/split
            imgdir.mkdir(parents=True,exist_ok=True);labdir.mkdir(parents=True,exist_ok=True)
            expected={images[i]['file_name'] for i in selected}
            if {p.name for p in imgdir.glob('*.jpg')}-expected:raise RuntimeError('Existing output does not match deterministic selection')
            def fetch(i):
                item=images[i];dest=imgdir/item['file_name']
                url=f'{BUCKET}/{source_split}2017/{item["file_name"]}'
                download(url,dest)
                with Image.open(dest) as image:
                    if image.size!=(item['width'],item['height']):raise RuntimeError(f'Image size mismatch: {dest}')
                    image.verify()
                w,h=item['width'],item['height'];lines=[];seen=set();counts=Counter()
                for b in boxes.get(i,[]):
                    x,y,bw,bh=b['bbox'];x1=max(0,x);y1=max(0,y);x2=min(w,x+bw);y2=min(h,y+bh)
                    if x2<=x1 or y2<=y1:continue
                    c=COCO_IDS.index(b['category_id'])
                    row=f'{c} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}'
                    if row not in seen:lines.append(row);seen.add(row);counts[NAMES[c]]+=1
                (labdir/dest.with_suffix('.txt').name).write_text('\n'.join(lines),encoding='utf-8')
                provenance={'split':split,'source_split':source_split,'coco_image_id':i,'filename':item['file_name'],
                    'download_url':url,'original_photo_page':item.get('flickr_url'),'license_metadata':licenses[item['license']],
                    'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'target_boxes':len(lines),
                    'attribution_status':'Photographer name is not provided in COCO metadata; verify original photo page before public display/reuse.'}
                return counts,provenance
            totalcounts=Counter();negatives=0
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs=[pool.submit(fetch,i) for i in selected]
                for n,job in enumerate(as_completed(jobs),1):
                    counts,row=job.result();totalcounts.update(counts);source_rows.append(row);negatives+=row['target_boxes']==0
                    if n%100==0 or n==len(selected):print(f'{split}: {n}/{len(selected)} downloaded and verified',flush=True)
            manifest['splits'][split]={'images':len(selected),'negatives':negatives,'boxes':dict(totalcounts),'coco_image_ids':selected,'source_split':source_split}
        del boxes,images
    config={'path':str(DATA),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(NAMES))}
    (DATA/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    (DATA/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (DATA/'image_sources.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in sorted(source_rows,key=lambda r:(r['split'],r['coco_image_id'])))+'\n',encoding='utf-8')
    inspect_data(DATA/'data.yaml',DATA/'integrity_check.json')
    selected=[i for s in manifest['splits'].values() for i in s['coco_image_ids']]
    assert len(selected)==len(set(selected))==5500
    assert not set(selected)&excluded
    print(f'READY: {DATA}',flush=True)
if __name__=='__main__':run()
