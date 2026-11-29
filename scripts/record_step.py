"""Append an actual operation summary and preserve a new point-in-time source/run snapshot."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import uuid

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent.parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',required=True)
    parser.add_argument('--kind',default='project_operation')
    args=parser.parse_args()
    moment=datetime.now(ZoneInfo('America/Tijuana'))
    identifier=moment.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    evidence=ROOT/'evidence'
    snapshot=evidence/'step_snapshots'/identifier
    snapshot.mkdir(parents=True,exist_ok=False)
    sources=[]
    for source in ROOT.iterdir():
        if source.is_file() and source.suffix.lower() in {'.py','.ps1','.cmd','.txt','.md'}:
            sources.append((source,Path('project')/source.name))
    for source in (ROOT/'scripts').glob('*'):
        if source.is_file():sources.append((source,Path('project/scripts')/source.name))
    if (BASE/'AGENTS.md').exists():
        sources.append((BASE/'AGENTS.md',Path('project_rules/AGENTS.md')))
    for source in (ROOT/'control/background_training').glob('*.json'):
        sources.append((source,Path('training_control')/source.name))
    for run in (ROOT/'runs/train').glob('*'):
        for name in ['args.yaml','results.csv']:
            source=run/name
            if source.exists():sources.append((source,Path('runs/train')/run.name/name))
    records=[]
    for source,relative in sources:
        content=source.read_bytes()
        target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
        records.append({'source':str(source),'snapshot':relative.as_posix(),'bytes':len(content),
                        'sha256':hashlib.sha256(content).hexdigest()})
    event={'id':identifier,'recorded_at':moment.isoformat(timespec='seconds'),'kind':args.kind,
           'operator':'Codex AI assistant','summary':args.summary,'files':records,
           'ongoing_training_log':str(ROOT/'control/background_training/console.log'),
           'scope':'Point-in-time file copies while training may continue. Summary is not a full chat/tool transcript. No retrospective screenshots generated.'}
    (snapshot/'event.json').write_text(json.dumps(event,ensure_ascii=False,indent=2),encoding='utf-8')
    with (evidence/'operations.jsonl').open('a',encoding='utf-8') as journal:
        journal.write(json.dumps(event,ensure_ascii=False)+'\n')
    print(f'Preserved {len(records)} files. Journal: {evidence / "operations.jsonl"}')

if __name__=='__main__':main()
