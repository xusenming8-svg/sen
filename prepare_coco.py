"""Build a reproducible six-class traffic subset from official COCO train/val2017.

The HTTPS S3 path addresses the same public COCO image bucket without the
images.cocodataset.org HTTPS certificate mismatch. TLS checking stays enabled.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen
import zipfile

BUCKET = 'https://s3.amazonaws.com/images.cocodataset.org'
NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck']
COCO_IDS = [1, 2, 3, 4, 6, 8]


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return
    partial = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'RoadGuard-Student-Research/1.0'}), timeout=90) as source:
                expected = int(source.headers.get('Content-Length', 0))
                with partial.open('wb') as target:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
            if expected and partial.stat().st_size != expected:
                raise IOError(f'Incomplete download: {url}')
            partial.replace(dest)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def choose(annotation, count, seed):
    per_image = defaultdict(list)
    id_map = {old: new for new, old in enumerate(COCO_IDS)}
    for box in annotation['annotations']:
        if box['category_id'] in id_map:
            per_image[box['image_id']].append(box)
    # COCO crowd regions cannot be represented as normal instance boxes here.
    # Exclude the WHOLE image instead of silently teaching unlabelled crowd objects as background.
    per_image = {i: boxes for i, boxes in per_image.items() if not any(b.get('iscrowd') for b in boxes)}
    pools = defaultdict(list)
    for image_id, boxes in per_image.items():
        for cls in {b['category_id'] for b in boxes}:
            pools[cls].append(image_id)
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    selected, seen = [], set()
    while len(selected) < count:
        added = False
        # Round-robin sampling makes uncommon buses, trucks and bikes visible in the starter set.
        for cls in COCO_IDS:
            while pools[cls] and pools[cls][-1] in seen:
                pools[cls].pop()
            if pools[cls] and len(selected) < count:
                image_id = pools[cls].pop()
                selected.append(image_id)
                seen.add(image_id)
                added = True
        if not added:
            raise ValueError(f'Only {len(selected)} eligible images; requested {count}')
    images = {i['id']: i for i in annotation['images']}
    return [(images[i], per_image[i]) for i in selected], id_map


def prepare(args):
    import yaml
    from PIL import Image
    if min(args.train_images, args.val_images) < 1:
        raise ValueError('Both split sizes must be positive')
    output, cache = args.output.resolve(), args.cache.resolve()
    archive = cache / 'annotations_trainval2017.zip'
    print('Fetching official COCO annotations (~241 MiB), then only selected images.', flush=True)
    download(f'{BUCKET}/annotations/annotations_trainval2017.zip', archive)
    config = {'path': '.', 'train': 'images/train', 'val': 'images/val', 'names': dict(enumerate(NAMES))}
    manifest = {'source': 'COCO 2017', 'bucket': BUCKET, 'seed': 42,
                'coco_category_ids': dict(zip(NAMES, COCO_IDS)), 'splits': {}}
    for split, amount in [('train', args.train_images), ('val', args.val_images)]:
        with zipfile.ZipFile(archive) as z:
            annotation = json.loads(z.read(f'annotations/instances_{split}2017.json'))
        selected, id_map = choose(annotation, amount, 42)
        del annotation
        image_dir, label_dir = output / 'images' / split, output / 'labels' / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        expected_files = {i['file_name'] for i, _ in selected}
        existing = {p.name for p in image_dir.glob('*.jpg')}
        if existing - expected_files:
            raise ValueError('Output contains a different subset. Use a new --output directory.')

        def fetch(item):
            image, boxes = item
            destination = image_dir / image['file_name']
            download(f'{BUCKET}/{split}2017/{image["file_name"]}', destination)
            with Image.open(destination) as loaded:
                if loaded.size != (image['width'], image['height']):
                    raise ValueError(f'Unexpected image size: {destination}')
                loaded.verify()
            w, h = image['width'], image['height']
            lines, counts = [], Counter()
            for box in boxes:
                x, y, bw, bh = box['bbox']
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x+bw), min(h, y+bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                cls = id_map[box['category_id']]
                lines.append(f'{cls} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
                counts[NAMES[cls]] += 1
            (label_dir / destination.with_suffix('.txt').name).write_text('\n'.join(lines) + '\n', encoding='utf-8')
            return counts

        counts = Counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(fetch, item) for item in selected]
            for n, job in enumerate(as_completed(futures), 1):
                counts.update(job.result())
                if n % 50 == 0 or n == amount:
                    print(f'{split}: {n}/{amount}', flush=True)
        manifest['splits'][split] = {'images': amount, 'coco_image_ids': [i['id'] for i, _ in selected],
                                     'boxes': dict(counts)}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Dataset ready: {output / "data.yaml"}', flush=True)
