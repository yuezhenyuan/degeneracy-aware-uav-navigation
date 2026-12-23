"""Bounded restart of this experiment's adopted process only; never kills processes."""
import argparse,json,os,subprocess,time
from pathlib import Path

def identity(pid):
    try:return Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()[19]
    except OSError:return None

def run(config):
    path=Path(config);c=json.loads(path.read_text());base=Path(c['root']);adopt=c['pid'];birth=c.get('birth') or identity(adopt);restarts=[]
    while not(base/'STOP').exists():
        if identity(adopt)!=birth or birth is None:
            restarts=[t for t in restarts if time.time()-t<3600]
            if len(restarts)>=3:
                (base/'supervisor_status.json').write_text(json.dumps(dict(status='restart_limit',time=time.time())));time.sleep(60);continue
            with(base/c.get('log','runner.log')).open('a')as log:
                p=subprocess.Popen(c['command'],cwd=c['cwd'],env=dict(os.environ,**c.get('env',{})),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            adopt=p.pid;birth=identity(adopt);restarts.append(time.time())
            (base/'runner_process.json').write_text(json.dumps(dict(pid=adopt,birth=birth,session='dard44_gpu_20261220_002',restarted=True)))
        (base/'supervisor_status.json').write_text(json.dumps(dict(status='monitoring',pid=adopt,birth=birth,restarts_last_hour=len(restarts),updated=time.time())))
        time.sleep(60)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(a.config)
