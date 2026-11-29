"""Optional Cityscapes semantic pole demo. Outputs pixels, not pole instances or distance."""
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
MODEL_REVISION = '21b3847fae21ddee674abd31129307b6a1235bd9'
REPO = 'nvidia/segformer-b0-finetuned-cityscapes-1024-1024'


def fetch_model(_):
    from prepare_coco import download
    import torch
    from safetensors.torch import save_file
    dest = ROOT / 'models' / 'segformer-cityscapes-b0'
    for filename in ['config.json', 'preprocessor_config.json', 'pytorch_model.bin', 'README.md']:
        download(f'https://huggingface.co/{REPO}/resolve/{MODEL_REVISION}/{filename}', dest / filename)
    # Convert only the official state dictionary, loading tensors with weights_only=True.
    weights = torch.load(dest / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    save_file(weights, str(dest / 'model.safetensors'), metadata={'format': 'pt'})
    (dest / 'source.json').write_text(json.dumps({'repo': REPO, 'revision': MODEL_REVISION}, indent=2))
    print(f'Model ready: {dest}')


def segment_demo(args):
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    if not 0 <= args.conf <= 1:
        raise ValueError('--conf must be within [0, 1]')
    source = Path(args.source).resolve()
    model_dir = ROOT / 'models' / 'segformer-cityscapes-b0'
    # Old checkpoint metadata says size=512; expose a larger input for thin objects.
    # Map legacy reduce_labels explicitly instead of silently ignoring it.
    config = json.loads((model_dir / 'preprocessor_config.json').read_text())
    processor = SegformerImageProcessor(
        do_resize=True, size={'height': args.imgsz, 'width': args.imgsz},
        image_mean=config['image_mean'], image_std=config['image_std'],
        resample=config.get('resample', 2), do_reduce_labels=config.get('reduce_labels', False))
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True).to(args.device).eval()
    if model.config.id2label[5] != 'pole':
        raise ValueError('Unexpected class mapping')
    with Image.open(source) as loaded:
        image = loaded.convert('RGB')
    inputs = processor(images=image, return_tensors='pt').to(args.device)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=(image.height, image.width),
                                                 mode='bilinear', align_corners=False)
        prob = logits.softmax(dim=1)[0]
        labels = prob.argmax(dim=0)
        pole = ((labels == 5) & (prob[5] >= args.conf)).cpu().numpy()
        labels = labels.to(torch.uint8).cpu().numpy()
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    canvas = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    canvas[pole] = (canvas[pole].astype(float) * .25 + np.array([255, 255, 0]) * .75).astype(np.uint8)
    cv2.putText(canvas, 'CYAN = pole pixels; no instance/distance guarantee', (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1, cv2.LINE_AA)
    out = ROOT / 'runs' / 'pole' / time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    for filename, array in [('overlay.jpg', canvas), ('labels.png', labels), ('pole_mask.png', pole.astype(np.uint8)*255)]:
        ok, encoded = cv2.imencode(Path(filename).suffix, array)
        if not ok:
            raise RuntimeError('Image encoding failed')
        (out / filename).write_bytes(encoded.tobytes())
    report = {'source': str(source), 'repo': REPO, 'revision': MODEL_REVISION, 'threshold': args.conf,
              'pole_pixels': int(pole.sum()), 'image_size': list(image.size), 'input_size': args.imgsz,
              'inference_and_resize_seconds': elapsed, 'device': args.device,
              'note': 'Single-image semantic demo, not real-time/end-to-end benchmark or collision warning'}
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f'Results: {out}')
    if args.show:
        cv2.imshow('Cityscapes pole segmentation - any key to close', canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
