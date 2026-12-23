"""Independent 60-second report sync and bounded collector recovery; no LLM/API."""
import argparse,json,os,signal,subprocess,time,traceback,shutil
from pathlib import Path
from recovery_overnight.common import read,write
from recovery_overnight.collector import SSH,SERVER
REMOTE='/home/yunqi/DARD-Nav/recovery_temporal_20261221_001'

def alive(pid,needle):
    try:return needle in Path('/proc/%d/cmdline'%pid).read_bytes() and Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False

def run(root,collection):
    root=Path(root);old=Path(collection);reports=root/'remote_reports';reports.mkdir(exist_ok=True);retries=[];last=0
    while not(root/'STOP').exists():
        error=None
        try:
            output=subprocess.check_output(SSH+['cat '+REMOTE+'/progress.json'],text=True,timeout=20);remote=json.loads(output);write(reports/'progress.json',remote)
            subprocess.run(['rsync','-az','--timeout=20','--include=REPORT.md','--include=OVERNIGHT_REPORT.md','--include=method_summary.json','--include=all_trials.csv','--include=ablation_results.csv','--include=per_trajectory_results.csv','--include=review_summary.csv','--include=*.png','--exclude=*','-e','ssh -o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=192.168.111.182',SERVER+':'+REMOTE+'/',str(reports)+'/'],timeout=40,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);last=time.time()
        except Exception as e:error=str(e);remote=read(reports/'progress.json')
        progress=read(old/'collection/collection_progress.json');pid=read(old/'collector_process.json').get('pid',0)
        if not alive(pid,b'recovery_overnight.collector') and progress.get('phase')not in ('planned_300_complete','pilot_gate_failed') and not(old/'STOP').exists():
            retries=[t for t in retries if time.time()-t<3600]
            if len(retries)<3:
                with(old/'collection.log').open('a')as f:p=subprocess.Popen(['bash',str(old/'start_collection.sh')],cwd='/home/butterfly/nav_ws',stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                write(old/'collector_process.json',dict(pid=p.pid,session='dard44_collection_resumed',time=time.time()));retries.append(time.time())
        write(root/'progress.json',dict(remote=remote,last_successful_update=last,connection_error=error,collection=progress,collection_events=len(read(old/'collection/events.json',[])),methods=read(reports/'method_summary.json',[]),local_free_gib=shutil.disk_usage(root).free/1024**3,updated=time.time()))
        time.sleep(60)
    subprocess.run(SSH+['touch '+REMOTE+'/STOP'],timeout=20)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--collection',required=True);a=p.parse_args();run(a.root,a.collection)
