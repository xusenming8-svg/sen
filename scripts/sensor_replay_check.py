"""Offline timestamp replay checker. No YOLO, no real radar, no collision alarm."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,csv,json,math,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
FIELDS=['frame_id','capture_ms','receive_ms','decision_ms','origin']

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not set(FIELDS)<=set(reader.fieldnames or []):raise ValueError(f'{path}: required columns {FIELDS}')
        rows=list(reader)
    ids=set()
    for row in rows:
        if not row['frame_id'] or row['frame_id'] in ids:raise ValueError('Missing/duplicate frame_id')
        ids.add(row['frame_id'])
        for key in ['capture_ms','receive_ms','decision_ms']:
            row[key]=float(row[key])
            if not math.isfinite(row[key]) or row[key]<0:raise ValueError('Timestamps must be finite and non-negative')
        if not row['capture_ms']<=row['receive_ms']<=row['decision_ms']:raise ValueError('Expected capture <= receive <= decision on normalized common clock')
        if row['origin'] not in {'synthetic_demo','recorded_sensor','video_file'}:raise ValueError('Specify supported origin; do not mislabel simulated data')
    return rows

def match(video,radar,max_age_ms):
    out=[]
    for v in video:
        # Causal availability: a radar packet cannot be used before it arrived.
        available=[r for r in radar if r['capture_ms']<=v['capture_ms'] and r['receive_ms']<=v['decision_ms']]
        latest=max(available,key=lambda r:(r['capture_ms'],r['receive_ms'])) if available else None
        row={'video_frame_id':v['frame_id'],'video_origin':v['origin'],'radar_frame_id':latest['frame_id'] if latest else '',
             'radar_origin':latest['origin'] if latest else '', 'status':'missing','capture_gap_ms':'',
             'radar_age_at_decision_ms':'','video_age_at_decision_ms':v['decision_ms']-v['capture_ms']}
        if latest:
            gap=v['capture_ms']-latest['capture_ms'];age=v['decision_ms']-latest['capture_ms']
            row.update(capture_gap_ms=gap,radar_age_at_decision_ms=age,status='matched_in_time' if max(gap,age)<=max_age_ms else 'stale')
        out.append(row)
    return out

def write_csv(path,rows,fields=None):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def self_check():
    def r(i,c,recv=None,dec=None):
        recv=c if recv is None else recv
        return dict(frame_id=i,capture_ms=c,receive_ms=recv,decision_ms=recv if dec is None else dec,origin='synthetic_demo')
    video=[r('v0',0,0,10),r('v1',100,105,110),r('v2',250,255,260),r('v3',80,85,90)]
    radar=[r('future',120),r('old',20),r('late',90,200)] # intentionally out of order
    rows=match(video,radar,100)
    assert [x['status'] for x in rows]==['missing','matched_in_time','stale','matched_in_time']
    assert rows[1]['radar_frame_id']=='old' # 90ms frame not yet received; 120ms frame from future
    assert rows[2]['radar_frame_id']=='future'
    boundary=match([r('v',100,100,120)],[r('r',20)],100)[0]
    assert boundary['status']=='matched_in_time'
    assert match([r('v',100,100,121)],[r('r',20)],100)[0]['status']=='stale'
    return {'checks_passed':['missing data','future capture excluded','late arrival excluded','out-of-order input','stale data','age boundary'],
            'scope':'Synthetic software checks only. No real camera/radar or phone safety/performance test.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('demo');sub.add_parser('self-check')
    c=sub.add_parser('check');c.add_argument('--video',required=True);c.add_argument('--radar',required=True);c.add_argument('--out',required=True)
    c.add_argument('--max-age-ms',type=float,default=100);c.add_argument('--common-clock-confirmed',action='store_true',required=True)
    args=p.parse_args()
    if args.mode=='self-check':print(json.dumps(self_check(),indent=2));return
    now=datetime.now(ZoneInfo('America/Tijuana'))
    if args.mode=='demo':
        folder=ROOT/'evidence/hardware_independent_replay'/(now.strftime('%Y%m%d_%H%M%S_%f')+'_SYNTHETIC');folder.mkdir(parents=True,exist_ok=False)
        def row(i,c,recv,dec):return dict(frame_id=i,capture_ms=c,receive_ms=recv,decision_ms=dec,origin='synthetic_demo')
        videos=[row('v0',0,5,10),row('v1',100,105,110),row('v2',250,255,260),row('v3',400,405,410)]
        radars=[row('r0',20,30,30),row('r1',90,200,200),row('r2',120,130,130),row('r3',390,395,395)]
        vp=folder/'video_timeline_SYNTHETIC.csv';rp=folder/'radar_timeline_SYNTHETIC.csv'
        write_csv(vp,videos,FIELDS);write_csv(rp,radars,FIELDS);max_age=100
    else:
        folder=Path(args.out);folder.mkdir(parents=True,exist_ok=False)
        vp=Path(args.video);rp=Path(args.radar);max_age=args.max_age_ms
        if not math.isfinite(max_age) or max_age<=0:raise ValueError('max age must be finite and positive')
    videos=read_rows(vp);radars=read_rows(rp)
    if not videos:raise ValueError('Video timeline is empty')
    output=match(videos,radars,max_age)
    write_csv(folder/'time_alignment.csv',output)
    summary={'recorded_at':now.isoformat(timespec='seconds'),'operator':'Codex-generated software; invocation is recorded in actual chat',
      'synthetic_demo':args.mode=='demo','max_age_ms':max_age,'origin_labels':sorted({x['origin'] for x in videos+radars}),
      'clock_assumption':'Input capture/receive/decision times already normalized to a common clock. This tool does not synchronize hardware clocks.',
      'counts':{k:sum(x['status']==k for x in output) for k in ['matched_in_time','missing','stale']},
      'inputs':[{'path':str(q),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in [vp,rp]],'software_checks':self_check(),
      'limitations':'Time matching only; no object association, calibration, actual camera/radar, video decode, YOLO inference, mobile runtime, collision detection or real latency measurement. 100ms demo threshold is arbitrary, not a validated safety limit.'}
    (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.mode=='demo':
        (folder/'说明.md').write_text('# 模拟时间轴软件调试\n\n全部输入由程序人工构造，不是摄像头、雷达或手机实测。演示正常时间匹配、缺失、过旧与迟到数据的处理；不产生碰撞报警。100ms只是调试阈值。\n',encoding='utf-8')
    print('SYNTHETIC SOFTWARE DEMO; NOT A REAL SENSOR EXPERIMENT' if args.mode=='demo' else 'OFFLINE TIMESTAMP CHECK; NOT A COLLISION ALARM')
    print(json.dumps(summary['counts'],ensure_ascii=False));print('Output:',folder)
if __name__=='__main__':main()
