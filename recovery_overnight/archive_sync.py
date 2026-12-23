"""Retry interrupted uploads independently; never discard unverified raw records."""
import argparse,time,traceback
from pathlib import Path
from .common import read,write,stopped
from .collector import mirror,reclaim_own_verified

def run(root):
    root=Path(root)
    while not stopped(root.parent):
        pending=[];errors=[]
        try:mirror(root)
        except Exception as e:errors.append(str(e))
        for result in sorted((root/'runs').glob('*/attempt_*/overnight_result.json')):
            directory=result.parent
            if (directory/'sensors.bag').exists() and not(directory/'remote_verified.json').exists():pending.append(directory)
        for directory in pending[:2]:
            if stopped(root.parent):break
            try:mirror(root,directory)
            except Exception as e:errors.append(str(e))
        reclaim_own_verified(root)
        write(root/'archive_progress.json',dict(updated=time.time(),pending=len(pending),errors=errors,policy='Retain original evidence until remote SHA256 matches; resume partial transfers'))
        time.sleep(60)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
