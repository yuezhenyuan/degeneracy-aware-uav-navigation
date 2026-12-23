"""Local navigation gate. Does not use truth to select/calculate online corrections."""
import json,os,shutil,subprocess,time
from pathlib import Path
from .common import read,write,digest,sha
from .collector import SSH,SERVER,REMOTE

def maybe_run(root,remote):
    root=Path(root)
    if (root/'navigation_done.json').exists()or(root/'navigation_process.json').exists():return
    request=read(root/'remote_reports/navigation_request.json')
    if not request.get('passed'):
        write(root/'navigation_status.json',dict(status='waiting_for_multiseed_gate',targets=dict(recovery_rmse=.5,full_rmse=.8,endpoint=.3),reason='No claim of online success before actual simulation'));return
    # A legacy estimator checkpoint cannot silently be attached to the new navigation version.
    if not request['cohort'].startswith('new_'):
        write(root/'navigation_status.json',dict(status='estimator_version_gate',reason='Model belongs to legacy collection; wait for current-estimator cohort'));return
    ws=Path('/home/butterfly/nav_ws');locked=read(root/'collection/dataset_lock.json')['estimator']
    params=read(ws/'learning_compensation/configs/corridor.json')['estimator']['required_ros_params']
    version=digest(dict(estimator=locked,parameters=params))[:16]
    if not request['cohort'].startswith('new_'+version+'_') or any(sha(ws/path)!=value for path,value in locked['source_sha256'].items()) or sha(ws/locked['binary'])!=locked['binary_sha256']:
        write(root/'navigation_status.json',dict(status='estimator_version_gate',reason='Current binary/source does not match model collection'));return
    out=root/'navigation';out.mkdir(exist_ok=True);model=out/'model.pt'
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostKeyAlias=192.168.111.182',SERVER+':'+request['checkpoint'],str(model)],check=True,timeout=60)
    script=out/'run_navigation.sh';script.write_text('#!/bin/bash\nset -eo pipefail\nsource /opt/ros/noetic/setup.bash\nsource /home/butterfly/nav_ws/devel/setup.bash\ncd /home/butterfly/nav_ws\nexec /usr/bin/python3 -m recovery_overnight.navigation_runner --root '+repr(str(out))+' --model '+repr(str(model))+'\n')
    with(out/'runner.log').open('a')as f:p=subprocess.Popen(['bash',str(script)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    write(root/'navigation_process.json',dict(pid=p.pid,request=request));write(root/'navigation_status.json',dict(status='running',output=str(out)))
