"""Independent SSH recovery/deployment; no APIs, no global process cleanup."""
import os,sys,time,json,tarfile,subprocess,hashlib,shlex,fcntl,io
from pathlib import Path
P=Path(__file__).parent;WS=Path('/home/butterfly/nav_ws');HOST='yunqi@192.168.111.182'
CODE='/home/yunqi/DARD-Nav/displacement_ablation_20261215_001'
RUN='/home/yunqi/DARD-Nav/training_runs/displacement_ablation_20261215_001'
BASE='/home/yunqi/DARD-Nav/training_runs/formal_001_20261214'
SPLIT='/home/yunqi/DARD-Nav/data_preparation_20261214_001/fixed_split.json'
PY='/home/yunqi/DARD-Nav/data_preparation_20261214_001/.venv/bin/python'
SSH=['ssh','-A','-o','IPQoS=none','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2',HOST]
lock=(P/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def status(stage,**kw):
 d=dict(stage=stage,updated_at=time.time(),server=HOST,remote_run=RUN,**kw);tmp=P/'STATUS.tmp';tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(P/'STATUS.json');print(json.dumps(d,ensure_ascii=False),flush=True)
def remote(code,timeout=40):return subprocess.run(SSH+['python3 -c '+shlex.quote(code)],capture_output=True,timeout=timeout)
archive=P/'source_bundle.tar.gz'
if not archive.exists():
 with tarfile.open(archive,'w:gz') as t:
  t.add(WS/'learning_compensation',arcname='learning_compensation',filter=lambda info:None if '__pycache__'in info.name or info.name.endswith('.pyc')else info)
sha=hashlib.sha256(archive.read_bytes()).hexdigest();deadline=time.monotonic()+7200;started=False
status('waiting_for_server',source_sha256=sha)
while time.monotonic()<deadline:
 try:
  r=remote('print("connected")')
  if r.returncode:
   status('waiting_for_server',last_error=r.stderr.decode(errors='replace').strip());time.sleep(30);continue
  if not started:
   # Tar upload is immutable in a new code directory; original source/run untouched.
   upload=f'''from pathlib import Path
import sys,tarfile,io,hashlib
p=Path({CODE!r});p.mkdir(exist_ok=True)
b=sys.stdin.buffer.read()
assert hashlib.sha256(b).hexdigest()=={sha!r}
receipt=p/'source_bundle.sha256'
if receipt.exists():
 assert receipt.read_text().strip()=={sha!r}, 'Existing code deployment differs'
else:
 if (p/'source').exists(): raise RuntimeError('Unsealed source directory exists')
 with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as t:t.extractall(p/'source',filter='data')
 (p/'source_bundle.tar.gz').write_bytes(b);receipt.write_text({sha!r})
print('uploaded')'''
   r=subprocess.run(SSH+['python3 -c '+shlex.quote(upload)],input=archive.read_bytes(),capture_output=True,timeout=90)
   if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace'))
   launch=f'''from pathlib import Path
import json,os,subprocess,signal,fcntl
root=Path({CODE!r});lock=(root/'launch.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
receipt=root/'launch.json'
if receipt.exists():
 print(receipt.read_text());raise SystemExit(0)
if Path({RUN!r}).exists():raise RuntimeError('Existing experiment without launch receipt; refusing overwrite')
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
available=[r.split(', ')for r in gpus.strip().splitlines() if r and float(r.split(', ')[2])<1024 and float(r.split(', ')[3])<5 and r.split(', ')[1]not in apps]
if not available:print('GPU_BUSY');raise SystemExit(75)
gpu=available[0];env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu[1],DARD_GPU_UUID=gpu[1],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',MPLBACKEND='Agg')
with (root/'experiment.log').open('ab',buffering=0) as log:
 p=subprocess.Popen([{PY!r},'-u','-m','learning_compensation.training.displacement_experiment','--split',{SPLIT!r},'--baseline',{BASE!r},'--config',str(root/'source/learning_compensation/configs/displacement_round1.json'),'--output',{RUN!r}],cwd=root/'source',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=lambda:signal.signal(signal.SIGHUP,signal.SIG_IGN),close_fds=True)
d=dict(pid=p.pid,gpu=gpu,output={RUN!r},code=str(root/'source'),log=str(root/'experiment.log'),source_bundle_sha256={sha!r})
receipt.write_text(json.dumps(d,indent=2));print(json.dumps(d))'''
   r=remote(launch)
   if r.returncode==75:status('waiting_for_idle_gpu');time.sleep(30);continue
   if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace'))
   info=json.loads(r.stdout);started=True;status('launched',launch=info)
  probe=f'''from pathlib import Path
import json,os
p=Path({RUN!r});root=Path({CODE!r});d={{'complete':(p/'experiment_complete.json').exists()}}
f=p/'displacement/progress.json'
if f.exists():d['progress']=json.loads(f.read_text())
receipt=json.loads((root/'launch.json').read_text());pid=receipt['pid']
try:
 stat=Path('/proc')/str(pid)/'stat';s=stat.read_text();d['alive']=s.split(') ',1)[1][0]!='Z'
except FileNotFoundError:d['alive']=False
if not d['alive'] and not d['complete']:d['failure_log_tail']=(root/'experiment.log').read_text(errors='replace')[-4000:]
print(json.dumps(d))'''
  r=remote(probe)
  if r.returncode:status('running_connection_lost');time.sleep(30);continue
  data=json.loads(r.stdout);status('complete' if data['complete']else 'running',**data)
  if data['complete']:
   destination=P/'server_results';destination.mkdir(exist_ok=True)
   cmd=SSH+[f'tar -C {shlex.quote(RUN)} -czf - comparison label_audit.json gradient_check.json experiment_complete.json displacement/config.json displacement/final_summary.json displacement/history.jsonl displacement/displacement_contract.json']
   r=subprocess.run(cmd,capture_output=True,timeout=180)
   if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace'))
   with tarfile.open(fileobj=io.BytesIO(r.stdout),mode='r:gz') as t:
    for member in t.getmembers():
     assert str((destination/member.name).resolve()).startswith(str(destination.resolve())+'/') and not member.issym() and not member.islnk()
    t.extractall(destination)
   status('complete_results_downloaded',report=str(destination/'comparison/对照结果报告.md'))
   subprocess.run(['notify-send','位移损失对照完成',str(destination/'comparison/对照结果报告.md')],check=False)
   break
  if not data['alive']:status('experiment_failed',**data);break
  time.sleep(30)
 except (subprocess.TimeoutExpired,ConnectionError) as e:
  status('connection_interrupted',last_error=str(e));time.sleep(30)
 except Exception as e:
  status('failed',last_error=str(e));raise
else:status('connection_or_experiment_timeout',note='No automatic rerun or overwrite; inspect remote state before continuing')
