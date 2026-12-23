"""SSH-disconnect-safe local report retrieval only; no APIs or model control."""
import json,time,subprocess,tarfile,io,fcntl
from pathlib import Path
P=Path(__file__).parent;lock=(P/'collector.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
BASE='/home/yunqi/DARD-Nav/training_runs/inference_supervision_20261215_001'
SSH=['ssh','-A','-o','IPQoS=none','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','yunqi@192.168.111.182']
deadline=time.monotonic()+10800
while time.monotonic()<deadline:
 try:
  command="python3 -c "+__import__('shlex').quote("from pathlib import Path;import json;p=Path("+repr(BASE)+");f=p/'experiment_complete.json';print(f.read_text()if f.exists()else(p/'orchestration.json').read_text())")
  r=subprocess.run(SSH+[command],capture_output=True,timeout=25)
  if r.returncode:time.sleep(30);continue
  d=json.loads(r.stdout);(P/'STATUS.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
  if d.get('stage')=='failed':break
  if d.get('complete'):
   r=subprocess.run(SSH+["python3 - <<'PY'\nimport tarfile,sys\nfrom pathlib import Path\np=Path("+repr(BASE)+")\nwith tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz')as t:\n for f in p.rglob('*'):\n  if f.is_file() and (f.suffix in ['.json','.jsonl','.csv','.md','.png']) and 'code_snapshot'not in f.parts and 'validation_epochs'not in f.parts:\n   t.add(f,arcname=str(f.relative_to(p)))\nPY"],capture_output=True,timeout=180,check=True)
   dst=P/'server_results';dst.mkdir(exist_ok=True)
   with tarfile.open(fileobj=io.BytesIO(r.stdout),mode='r:gz')as t:
    for m in t.getmembers():assert str((dst/m.name).resolve()).startswith(str(dst.resolve())+'/')and not m.issym()and not m.islnk()
    t.extractall(dst)
   (P/'STATUS.json').write_text(json.dumps(dict(stage='complete_results_downloaded',seeds=d['seeds'],report=str(dst/'对照报告.md')),ensure_ascii=False,indent=2))
   subprocess.run(['notify-send','部署输出监督对照完成',str(dst/'对照报告.md')],check=False)
   break
  time.sleep(30)
 except Exception as e:
  print(type(e).__name__,str(e),flush=True);time.sleep(30)
