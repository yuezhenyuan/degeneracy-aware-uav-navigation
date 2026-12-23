"""At most three scheduler restarts, respecting the original 12h deadline."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
from recovery_overnight.common import read,write

def run(root,source):
    root=Path(root);state=read(root/'state.json');deadline=state['deadline'];attempts=read(root/'service_state.json').get('attempts',0)
    assert read(root/'preflight_final/functional_checks.json').get('passed')
    assert all((root/'smoke'/m/'result.json').exists()for m in ('B3','B6'))
    while attempts<4 and time.time()<deadline and not(root/'STOP').exists():
        attempts+=1
        with(root/'scheduler.log').open('a')as f:p=subprocess.Popen([os.sys.executable,'-u','-m','recovery_temporal.scheduler','--root',str(root),'--source',source],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        write(root/'scheduler_process.json',dict(pid=p.pid,session='dard_temporal_20261221_001',started=time.time()));write(root/'service_state.json',dict(attempts=attempts,pid=p.pid,deadline=deadline))
        code=p.wait()
        if code==0:return
        write(root/'service_error.json',dict(exit_code=code,attempt=attempts,time=time.time()));time.sleep(20)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source',required=True);a=p.parse_args();run(a.root,a.source)
