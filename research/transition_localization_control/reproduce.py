"""Copy this and run.py/accurate_odom.py into a NEW empty directory before running."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from run import run
root=Path(__file__).resolve().parent
assert not any((root/n).exists() for n in ['A_lio','B_accurate','C_consistent']), 'Use a new directory; preserve historical data.'
with ThreadPoolExecutor(3) as pool:
 jobs={n:pool.submit(run,n,p,o) for n,p,o in [('A_lio',11471,'/lio/odom'),('B_accurate',11472,'/control_test/odom'),('C_consistent',11473,'/control_test/odom')]}
 (root/'comparison.json').write_text(json.dumps({n:f.result() for n,f in jobs.items()},indent=2))
