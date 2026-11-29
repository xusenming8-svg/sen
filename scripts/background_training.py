"""Detached single-GPU training with epoch-boundary pause and resumable rolling checkpoints."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'control' / 'background_training'


def now():
    return datetime.now(ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if default is None else default


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


@contextmanager
def lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def live(state):
    import psutil
    try:
        process = psutil.Process(state['pid'])
        return abs(process.create_time() - state['process_created']) < 1 and process.is_running()
    except (KeyError, TypeError, psutil.Error):
        # A restricted control process may not see an existing desktop worker.
        # A fresh heartbeat conservatively prevents launching a duplicate GPU job.
        try:
            fresh = abs(datetime.now(ZoneInfo('America/Tijuana')).timestamp() -
                        datetime.fromisoformat(state['updated_at']).timestamp()) < 30
            return bool(state.get('pid') and fresh and state.get('status') in
                        {'initializing','running','stop_requested','saving_and_stopping'})
        except (KeyError, TypeError, ValueError):
            return False


def default_job():
    run = ROOT / 'runs' / 'train' / 'traffic6_s960_background'
    if run.exists():
        run = run.with_name(run.name + '_' + time.strftime('%Y%m%d_%H%M%S'))
    return {'created_at': now(), 'model': str(ROOT / 'models' / 'yolo26s.pt'),
            'data': str(ROOT / 'datasets' / 'traffic6' / 'data.yaml'), 'run_dir': str(run),
            'epochs': 40, 'patience': 8, 'imgsz': 960, 'batch': 2, 'workers': 0,
            'lr0': 0.00005, 'device': '0', 'seed': 42}


def launch(control=CONTROL, *, clear_stop=True):
    control = Path(control).resolve()
    with lock(control / 'launch.lock'):
        state = read(control / 'state.json')
        if live(state):
            print('Training is already running. No second GPU job was started.')
            return state
        if state.get('status') == 'starting' and time.time()-state.get('launch_time', 0) < 30:
            print('Training is starting. Please check its status in a few seconds.')
            return state
        if state.get('status') == 'finished':
            print('This job is complete. Its best weights are retained.')
            return state
        stop_file = control / 'STOP.json'
        if not clear_stop and stop_file.exists():
            print('Stop already requested. No GPU job was started.')
            return state
        config = read(control / 'job.json')
        if not config:
            config = default_job()
            atomic_json(control / 'job.json', config)
        if clear_stop:
            stop_file.unlink(missing_ok=True)
        atomic_json(control / 'state.json', {'status':'starting', 'launch_time':time.time(),
                    'updated_at':now(), 'run_dir':config['run_dir']})
        logfile = control / 'console.log'
        try:
            with logfile.open('ab', buffering=0) as output:
                output.write(f'\n--- Background launch {now()} ---\n'.encode())
                env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1')
                child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'worker',
                        '--control', str(control)], cwd=ROOT, stdin=subprocess.DEVNULL,
                        stdout=output, stderr=subprocess.STDOUT, env=env,
                        creationflags=subprocess.CREATE_NO_WINDOW)
            print(f'Background launch requested (launcher PID {child.pid}).')
            print(f'Log: {logfile}')
            print('You can close this control window. Use the stop button before shutting down.')
        except Exception:
            atomic_json(control/'state.json',{'status':'failed','updated_at':now(),'error':traceback.format_exc()})
            raise
    return read(control/'state.json')


def stop(control=CONTROL, wait=False, timeout=900):
    control = Path(control).resolve()
    state = read(control/'state.json')
    if not live(state) and state.get('status') != 'starting':
        print(f'No active training worker. Last status: {state.get("status", "not_started")}')
        return state
    atomic_json(control/'STOP.json', {'requested_at':now()})
    print('Stop requested. Waiting for the current epoch, validation and checkpoint save.')
    if wait:
        started = time.monotonic()
        while time.monotonic()-started < timeout:
            state = read(control/'state.json')
            if state.get('status') in {'paused','finished'} and not live(state):
                print('SAVED AND STOPPED. You may now shut down Windows normally.')
                print(f'Completed epoch: {state.get("epoch_saved")}')
                return state
            if state.get('status') == 'failed' or (state.get('pid') and not live(state)):
                print('Worker ended unexpectedly. Check status/log; an earlier completed epoch may be recoverable.')
                return state
            time.sleep(1)
        print('Still waiting. Check the status window before shutting down.')
    return read(control/'state.json')


def status(control=CONTROL):
    control = Path(control).resolve()
    state = read(control/'state.json')
    print('BACKGROUND TRAINING STATUS')
    for key in ['status','updated_at','current_epoch','epoch_saved','target_epochs','best_fitness',
                'checkpoint','run_dir','error']:
        if key in state:
            print(f'{key}: {state[key]}')
    print('worker_alive:', live(state))
    print('stop_requested:', (control/'STOP.json').exists())
    print('Log:', control/'console.log')
    return state


def keep_awake(enabled):
    import ctypes
    # Keep system awake only while worker runs. Screen-off is allowed; no global power settings changed.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if enabled else 0))


def apply_early_stopping_policy(trainer, config):
    # Resume restores the saved stopper dict, which may carry infinite patience.
    # Reapply current policy after restoration while keeping its best-epoch history.
    patience = int(config.get('patience', 8))
    if patience < 0:
        raise ValueError('patience must be non-negative; 0 explicitly disables early stopping')
    trainer.args.patience = patience
    trainer.stopper.patience = patience or float('inf')
    return patience


MAP_KEY = 'metrics/mAP50-95(B)'


def validation_guard(history, policy):
    """Stop after consecutive low validation epochs, including any saved epochs before a resume."""
    peak = 0.0
    streak = 0
    for epoch, score in history:
        peak = max(peak, score)
        floor = max(policy['absolute_floor'], peak - policy['max_drop_from_peak'])
        if epoch >= policy['first_checked_epoch'] and score < floor:
            streak += 1
        else:
            streak = 0
    return {'epoch_map': score, 'floor': floor, 'bad_epochs': streak,
            'stop': streak >= policy['consecutive']}


def worker(control):
    import psutil
    control = Path(control).resolve()
    config = read(control/'job.json')
    state = {'status':'initializing', 'pid':os.getpid(),
             'process_created':psutil.Process().create_time(), 'updated_at':now(),
             'run_dir':config['run_dir'], 'target_epochs':config['epochs'], 'epoch_saved':0, 'data':config['data']}
    def update(**values):
        state.update(values, updated_at=now())
        atomic_json(control/'state.json',state)

    with lock(control/'worker.lock'):
        update()
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            keep_awake(True)
            sys.path.insert(0,str(ROOT))
            from roadguard import configure, load_dataset, inspect_data
            configure()
            import torch
            import yaml
            from ultralytics import YOLO
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable.')
            if shutil.disk_usage(control).free < 2 * 2**30:
                raise RuntimeError('Less than 2 GiB free disk space; free space before training.')
            cfg, base = load_dataset(config['data'])
            cfg['path'] = str(base)
            cfg.pop('download',None)
            resolved = control/'dataset.yaml'
            resolved.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            checked = inspect_data(resolved)
            if checked['splits']['train']['missing_classes']:
                raise ValueError('Some declared training classes have no labels.')
            recovery = control/'recovery'
            recovery.mkdir(exist_ok=True)
            current, previous = recovery/'resume.pt', recovery/'previous.pt'
            resume = None
            for candidate in [current, previous]:
                if not candidate.exists():
                    continue
                try:
                    # Only load checkpoints produced locally by this worker, with full optimizer state.
                    checkpoint = torch.load(candidate, map_location='cpu', weights_only=False)
                    saved_epoch = checkpoint['epoch'] + 1
                    if saved_epoch <= 0 or checkpoint.get('optimizer') is None:
                        raise ValueError('Not a resumable training checkpoint')
                    if saved_epoch >= config['epochs']:
                        update(status='finished', epoch_saved=saved_epoch)
                        return
                    resume = candidate
                    update(epoch_saved=saved_epoch,checkpoint=str(candidate))
                    del checkpoint
                    break
                except Exception as error:
                    print(f'Cannot use {candidate}: {error}', flush=True)
            if current.exists() and resume is None:
                raise RuntimeError('Recovery files were found but could not be loaded; originals were retained.')

            run_dir=Path(config['run_dir'])
            model=YOLO(str(resume or config['model']))
            committed={'epoch':state['epoch_saved'], 'heartbeat':0, 'user_paused':False}
            quality_policy = config.get('quality_guard')
            quality_history = []
            if quality_policy and resume:
                with (run_dir / 'results.csv').open(encoding='utf-8-sig', newline='') as results:
                    for row in csv.DictReader(results):
                        epoch = int(row['epoch'])
                        if epoch <= committed['epoch']:
                            quality_history.append((epoch, float(row[MAP_KEY])))

            def started(trainer):
                apply_early_stopping_policy(trainer, config)
                update(status='running', current_epoch=trainer.start_epoch+1,
                       resumed_from_epoch=trainer.start_epoch, model=config['model'],
                       patience=trainer.args.patience, imgsz=trainer.args.imgsz, batch=trainer.args.batch,
                       train_images=checked['splits']['train']['images'], val_images=checked['splits']['val']['images'])

            def batch_end(trainer):
                if time.monotonic()-committed['heartbeat'] >= 5:
                    committed['heartbeat']=time.monotonic()
                    update(status='stop_requested' if (control/'STOP.json').exists() else 'running',
                           current_epoch=trainer.epoch+1)

            def saved(trainer):
                if shutil.disk_usage(control).free < 2**30:
                    raise RuntimeError('Free disk space fell below 1 GiB. Prior recovery checkpoints retained.')
                temporary=recovery/'resume.pending.pt'
                with trainer.last.open('rb') as src, temporary.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                    dst.flush(); os.fsync(dst.fileno())
                if current.exists():
                    os.replace(current,previous)
                os.replace(temporary,current)
                committed['epoch']=trainer.epoch+1
                update(epoch_saved=committed['epoch'],checkpoint=str(current),
                       checkpoint_saved_at=now(),best_fitness=float(trainer.best_fitness),
                       current_epoch=trainer.epoch+1)
                # Deterministic short verification only; never set in the normal job.
                if config.get('test_pause_after_epoch') == committed['epoch']:
                    atomic_json(control/'STOP.json',{'requested_at':now(),'reason':'checkpoint verification'})

            def fit_end(trainer):
                # final_eval calls this event again with a shifted epoch; do not label it a new checkpoint.
                if committed['epoch'] != trainer.epoch+1:
                    return
                if (control/'STOP.json').exists() and committed['epoch'] < config['epochs']:
                    committed['user_paused']=True
                    trainer.stop=True
                    update(status='saving_and_stopping')
                elif quality_policy:
                    quality_history.append((committed['epoch'], float(trainer.metrics[MAP_KEY])))
                    result = validation_guard(quality_history, quality_policy)
                    update(quality_guard=result)
                    if result['stop']:
                        trainer.stop = True
                        update(stop_reason='validation_drop')
                        print(f'Validation guard stopped training after epoch {committed["epoch"]}: {result}',
                              flush=True)

            model.add_callback('on_train_start',started)
            model.add_callback('on_train_batch_end',batch_end)
            model.add_callback('on_model_save',saved)
            model.add_callback('on_fit_epoch_end',fit_end)
            common=dict(device=config['device'],workers=config['workers'],batch=config['batch'],
                        imgsz=config['imgsz'],patience=int(config.get('patience', 8)),save=True,save_period=-1,cache=False,
                        plots=True,save_dir=str(run_dir))
            if 'freeze' in config:
                common['freeze'] = config['freeze']
            if resume:
                model.train(resume=str(resume),data=str(resolved),**common)
            else:
                model.train(data=str(resolved), epochs=config['epochs'],optimizer='AdamW',
                            lr0=config['lr0'],lrf=.1,cos_lr=True,warmup_bias_lr=0,
                            warmup_epochs=float(config.get('warmup_epochs', 3.0)),
                            mosaic=.2,scale=.2,close_mosaic=int(config.get('close_mosaic', 10)),amp=True,
                            seed=config['seed'],deterministic=True,exist_ok=True,
                            project=str(run_dir.parent),name=run_dir.name,**common)
            update(status='paused' if committed['user_paused'] else 'finished',
                   epoch_saved=committed['epoch'],best_weights=str(run_dir/'weights/best.pt'))
            print('SAVED AND STOPPED' if committed['user_paused'] else 'TRAINING COMPLETED',flush=True)
        except BaseException:
            update(status='failed', error=traceback.format_exc())
            traceback.print_exc()
            raise
        finally:
            keep_awake(False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['start','stop','status','worker'])
    parser.add_argument('--control',type=Path,default=CONTROL)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    if args.command=='start':launch(args.control)
    elif args.command=='stop':stop(args.control,args.wait)
    elif args.command=='status':status(args.control)
    else:worker(args.control)


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
