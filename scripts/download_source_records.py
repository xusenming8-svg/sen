"""Archive official license/rule documents for an engineering audit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_coco import download
dest=ROOT/'evidence/source_documents'
sources=[
 ('ultralytics_8.4.210_LICENSE.txt','https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.210/LICENSE'),
 ('COCO_terms.htm','https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/termsofuse.htm'),
 ('SegFormer_LICENSE.txt','https://raw.githubusercontent.com/NVlabs/SegFormer/master/LICENSE'),
 ('SegFormer_model_card.md','https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/raw/21b3847fae21ddee674abd31129307b6a1235bd9/README.md'),
 ('ISEF_AI_use_table.pdf','https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf'),
 ('ISEF_2027_rule_changes.pdf','https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Rules/FINAL-Rule-Modifications-for-2026-27.pdf'),
 ('OCSEF_2027_preapproval_flowchart.pdf','https://ocsef.smapply.io/protected/nr/Dfgrr/2027_OCSEF_Pre-Approval_Flowchart_final_v2.pdf'),
 ('IUSD_2027_rules.txt','https://docs.google.com/document/d/1DXmZSxzeruVmIdwdIW4qSHUQzV0a1Feu_0LFUPWG6m8/export?format=txt'),
]
records=[]
for name,url in sources:
    row={'file':name,'url':url,'retrieved_at':datetime.now(ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')}
    try:
        download(url,dest/name)
        row.update(status='downloaded',sha256=hashlib.sha256((dest/name).read_bytes()).hexdigest())
    except Exception as e:
        row.update(status='failed',error=str(e))
    records.append(row)
(ROOT/'evidence/source_document_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps([{k:v for k,v in r.items() if k in ['file','status','error']} for r in records],ensure_ascii=False,indent=2))
