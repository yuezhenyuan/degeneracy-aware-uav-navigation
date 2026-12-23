"""60-second ordinary SSH synchronization and health reports, no model/API calls."""
import argparse,csv,io,json,os,shutil,subprocess,time,traceback
from pathlib import Path
from .common import read,write,stopped
from .collector import SSH,SERVER,REMOTE

def run(root):
    root=Path(root);reports=root/'remote_reports';reports.mkdir(exist_ok=True);start=time.time();history=[];last=None
    while True:
        good=False;err=None
        try:
            output=subprocess.check_output(SSH+['cat '+REMOTE+'/progress.json'],text=True,timeout=20);remote=json.loads(output);write(reports/'progress.json',remote);good=True
            # Only small explicit artifacts; no original bags/models traverse the dashboard endpoint.
            subprocess.run(['rsync','-az','--timeout=15','--include=progress.json','--include=method_summary.json','--include=all_trials.csv','--include=ablation_results.csv','--include=per_trajectory_results.csv','--include=OVERNIGHT_REPORT.md','--include=*.png','--include=navigation_request.json','--exclude=*','-e','ssh -o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=192.168.111.182',SERVER+':'+REMOTE+'/',str(reports)+'/'],timeout=35,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except Exception as e:err=str(e);remote=read(reports/'progress.json')
        c=read(root/'collection/collection_progress.json');events=read(root/'collection/events.json',[])
        best=remote.get('best',{});v=best.get('metrics',{}).get('recovery_rmse')
        if v is not None and(best.get('id')!=last):history.append(dict(value=v,id=best.get('id'),cohort=remote.get('cohort'),time=time.time()));last=best.get('id')
        progress=dict(updated=time.time(),remote_connected=good,remote_error=err,remote=remote,collection=c,valid_events=len(events),pilot_gate=read(root/'collection/pilot_gate.json'),local_free_gib=shutil.disk_usage(root).free/1024**3,elapsed_s=time.time()-start,methods=read(reports/'method_summary.json',[]),history=history[-300:])
        write(root/'progress.json',progress)
        if stopped(root):
            subprocess.run(SSH+['touch '+REMOTE+'/STOP'],timeout=15);break
        # Navigation runs only through a separately checked local gate.
        try:
            from .navigation import maybe_run
            maybe_run(root,remote)
        except Exception as e:write(root/'navigation_status.json',dict(status='diagnostic_error',error=str(e)))
        time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
