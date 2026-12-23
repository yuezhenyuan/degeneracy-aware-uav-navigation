import csv,hashlib,json,os,tempfile,time
from pathlib import Path

def read(p,default=None):
    try:return json.loads(Path(p).read_text())
    except (OSError,ValueError):return {} if default is None else default

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.tmp.%s'%os.getpid())
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));os.replace(temporary,p)

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def csvwrite(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w')as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def stopped(root):return (Path(root)/'STOP').exists()
