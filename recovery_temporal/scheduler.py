"""Bounded, resumable experiment scheduler. No legacy loop, no model/API calls."""
import argparse,collections,copy,datetime,fcntl,json,os,random,shutil,signal,sqlite3,subprocess,time,traceback
from pathlib import Path
import numpy as np
from recovery_overnight.common import read,write,digest,csvwrite
from recovery_overnight.engine import internal_split
from .cache import load
from .train import BASE
from .evaluation import diagnostic

SEEDS=[7,17,42,100,2026]

def proc_birth(pid):
    try:
        values=Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()
        return None if values[0]=='Z'else values[19]
    except OSError:return None

def alive(task):return task.get('birth')is not None and proc_birth(task.get('pid',0))==task['birth']

def config(method,recommended):
    c=dict(BASE,method=method,batch_size=recommended['batch_size'],amp=recommended['amp'])
    if method in ('B4','B5'):c.update(w_recovery=0.,w_smooth=0.)
    if method=='B3':c.update(d_model=32,num_heads=4,num_layers=2,dropout=.1)
    return c

class Scheduler:
    def __init__(self,root,source):
        self.root=Path(root);self.source=Path(source);self.root.mkdir(exist_ok=True);self.lock=(self.root/'scheduler.lock').open('a+');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.state=read(self.root/'state.json');self.start=self.state.get('started',time.time());self.end=self.state.get('deadline',self.start+12*3600);self.state.update(started=self.start,deadline=self.end)
        self.tasks=read(self.root/'tasks.json',[]);self.cohorts=read(self.root/'cohorts.json',[]);self.db=sqlite3.connect(self.root/'experiments.sqlite3');self.db.execute('CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,status TEXT,config TEXT,result TEXT)');self.db.commit()
        self.stop=False;self.target_parallel=2;self.samples=read(self.root/'resource_history.json',[]);self.last_monitor=0;self.last_report=0;self.last_cpu=None;self.last_disk=None;self.recommended=read(self.root/'preflight/recommended.json');self.handles={}
        for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,self.signal)
        write(self.root/'protocol.json',dict(deadline_beijing=datetime.datetime.fromtimestamp(self.end,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),budget_hours=12,test_sealed=True,old_legacy_search_stopped=True,validation_policy='Only internal development drives search. New validation reviewed with fixed selected epochs; never feeds hyperparameter search.',max_configs_per_branch=20,max_total_tasks=270,max_attempts=2,resource_reserve_gib=50,seed_list=SEEDS))
    def signal(self,*_):self.stop=True
    def save(self):
        write(self.root/'tasks.json',self.tasks);write(self.root/'cohorts.json',self.cohorts);write(self.root/'state.json',self.state)
        for t in self.tasks:self.db.execute('INSERT OR REPLACE INTO tasks VALUES(?,?,?,?)',(t['id'],t['status'],json.dumps(t['config']),json.dumps(t.get('result',{}))))
        self.db.commit()
    def add(self,cohort,name,c,role='development',fixed=None):
        if len(self.tasks)>=270:return
        split=read(Path(cohort['path'])/'split.json');train=split['train']if role=='development'else split['train']+split['development'];dev=split['development']if role=='development'else split['validation']
        ident=cohort['id']+'_'+name+'_s%d'%c['seed'];key=digest(dict(cohort=cohort['id'],config=c,role=role))
        if any(t.get('key')==key for t in self.tasks):return
        self.tasks.append(dict(id=ident,key=key,cohort=cohort['id'],name=name,method=c['method'],role=role,config=c,status='queued',attempt=0,data=cohort['path'],train=train,development=dev,fixed_epochs=fixed))
    def snapshot(self):
        index=read(self.root/'data/events.json',[]);available=read(self.source/'incoming/events.json',[]);initial=read(self.root/'audit/legacy_usage_audit.json').get('new_events',216)
        versions={e['estimator_version']for e in index};created=False
        for version in versions:
            es=[e for e in index if e['estimator_version']==version];previous=[c for c in self.cohorts if c['version']==version];last=max([c['count']for c in previous]+[0]);total=sum(e['estimator_version']==version for e in available)
            # First snapshot uses ALL initially available new trajectories, not another tiny subset.
            if not previous and len(es)<initial:continue
            # Subsequent snapshots use fresh 40 events or the final complete collection.
            final=len(es)>=300 and total>=300
            if previous and (len(es)-last<40 and not(final and len(es)>last)):continue
            if not es or len(es)==last:continue
            ident='v'+version+'_n%03d'%len(es);dest=self.root/'snapshots'/ident;dest.mkdir(parents=True,exist_ok=False);(dest/'events').mkdir()
            for m in es:shutil.copy2(self.root/'data/events'/(m['id']+'.npz'),dest/'events'/(m['id']+'.npz'))
            write(dest/'events.json',es);events=load(dest);train=[e for e in events if e['meta']['split']=='train'];val=[e for e in events if e['meta']['split']=='validation'];tr,dev=internal_split(train)
            split=dict(train=[e['meta']['run_id']for e in tr],development=[e['meta']['run_id']for e in dev],validation=[e['meta']['run_id']for e in val]);assert len(set(sum(split.values(),[])))==sum(map(len,split.values()))
            write(dest/'split.json',split);diagnostic(events,dest);diagnostic(dev,dest/'development_diagnostic');diagnostic(val,dest/'validation_diagnostic')
            cohort=dict(id=ident,path=str(dest),version=version,count=len(es),split_counts={k:len(v)for k,v in split.items()},phase='screen',search_round=0,no_improvement=0,best=1e30,final_collection=final)
            self.cohorts.append(cohort)
            # Every cohort uses identical full data/trigger rules across all methods.
            for method in ('B1','B2','B3','B4','B5','B6','B7'):self.add(cohort,method,config(method,self.recommended))
            for method in ('B6','B7'):
                prior=[t for t in self.tasks if t['status']=='complete'and t['role']=='development'and t['method']==method and 'no_'not in t['name']and t['cohort']!=ident]
                if prior:
                    latest_prior=max(prior,key=lambda t:next(c['count']for c in self.cohorts if c['id']==t['cohort']))['cohort'];prior=[t for t in prior if t['cohort']==latest_prior]
                    winner=min(prior,key=lambda t:t['result']['recovery_rmse']);self.add(cohort,method+'_warm_config',winner['config'])
            for name,flags in [('no_cross',dict(no_cross=True)),('no_velocity',dict(w_velocity=0.)),('no_recovery',dict(w_recovery=0.)),('no_integral',dict(w_position=0.))]:self.add(cohort,'B6_'+name,dict(config('B6',self.recommended),**flags))
            created=True
        if created:self.save()
    def available_gpus(self):
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=8).splitlines()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=8).splitlines();ours={t.get('pid')for t in self.tasks if t['status']=='running'};available=[]
        for line in lines:
            index,uuid,used,total=[v.strip()for v in line.split(',')]
            if float(used)>.75*float(total):continue
            if any(uuid in app and int(app.split(',')[0])not in ours for app in apps):continue
            available.append(index)
        return available
    def resources(self):
        try:
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=8).strip().splitlines();g=[x.strip()for x in lines[0].split(',')]
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=8);ours={t.get('pid')for t in self.tasks if t['status']=='running'};foreign=[line for line in apps.splitlines()if g[1]in line and int(line.split(',')[0])not in ours]
            sample=dict(time=time.time(),devices=[dict(index=q[0],utilization=float(q[2]),used_mib=float(q[3]),total_mib=float(q[4]))for q in [[v.strip()for v in line.split(',')]for line in lines]],available_devices=self.available_gpus(),gpu_util=float(g[2]),memory_used_mib=float(g[3]),memory_total_mib=float(g[4]),foreign_gpu_tasks=foreign,loadavg=Path('/proc/loadavg').read_text().strip(),free_gib=shutil.disk_usage(self.root).free/1024**3)
            cpu=np.array([int(x)for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]);previous=self.last_cpu;self.last_cpu=cpu
            if previous is not None:
                delta=cpu-previous;sample['cpu_busy_percent']=100*(1-(delta[3]+delta[4])/max(1,delta.sum()));sample['iowait_percent']=100*delta[4]/max(1,delta.sum())
            io=Path('/proc/self/io').read_text();sample['scheduler_io']=io
            devices={p.name for p in Path('/sys/block').iterdir()if not p.name.startswith(('loop','ram','dm-'))};rsec=wsec=0
            for line in Path('/proc/diskstats').read_text().splitlines():
                fields=line.split()
                if fields[2]in devices:rsec+=int(fields[5]);wsec+=int(fields[9])
            now=time.time()
            if self.last_disk:
                old_t,old_r,old_w=self.last_disk;sample['disk_read_mib_s']=(rsec-old_r)/2048/max(now-old_t,1e-3);sample['disk_write_mib_s']=(wsec-old_w)/2048/max(now-old_t,1e-3)
            self.last_disk=(now,rsec,wsec)
            self.samples.append(sample);write(self.root/'resource_history.json',self.samples);csvwrite(self.root/'resource_history.csv',[{k:v for k,v in s.items()if not isinstance(v,(dict,list))}for s in self.samples]);return sample
        except Exception as e:return dict(error=str(e),foreign_gpu_tasks=['unverified'],free_gib=0)
    def progress(self):
        sample=self.resources();running=[t for t in self.tasks if t['status']=='running'];complete=[t for t in self.tasks if t['status']=='complete'];leaderboards={}
        for c in self.cohorts:
            lb=[]
            for m in ('B1','B2','B3','B4','B5','B6','B7'):
                rows=[t for t in complete if t['cohort']==c['id']and t['method']==m and t['role']=='development']
                if rows:
                    best=min(rows,key=lambda t:t['result']['recovery_rmse']);lb.append(dict(method=m,trial=best['id'],**best['result']))
            baseline=read(Path(c['path'])/'development_diagnostic/physical_diagnostic.json').get('methods',{}).get('A1')
            if baseline:lb.append(dict(method='B0',trial='analytic',velocity_rmse=None,**baseline))
            leaderboards[c['id']]=lb
        recent=[s for s in self.samples if s['time']>time.time()-3600];avg=float(np.mean([s['gpu_util']for s in recent]))if recent else None
        rate=sum(t.get('finished',0)>time.time()-3600 for t in complete)
        progress=dict(started=self.start,updated=time.time(),last_successful_update=time.time(),deadline=self.end,phase=self.state.get('phase','running'),completed=len(complete),failed=sum(t['status']=='failed'for t in self.tasks),queued=sum(t['status']=='queued'for t in self.tasks),running=[dict(id=t['id'],method=t['method'],role=t['role'],**read(Path(t['output'])/'progress.json'))for t in running],parallel_limit=self.target_parallel,gpu=sample,gpu_average_last_hour=avg,effective_experiments_last_hour=rate,cohorts=self.cohorts,leaderboards=leaderboards,data=read(self.root/'data/progress.json'),original_test_sealed=True,elapsed_s=time.time()-self.start,remaining_s=max(0,self.end-time.time()))
        write(self.root/'progress.json',progress);self.last_monitor=time.time()
        if not sample.get('available_devices')or sample.get('free_gib',0)<50:self.target_parallel=0
        elif sample.get('memory_used_mib',0)>.7*sample.get('memory_total_mib',1):self.target_parallel=max(2,self.target_parallel-1)
        elif len(recent)>=2 and avg is not None and avg<65 and len(running)>=max(1,self.target_parallel) and sum(t['status']=='queued'for t in self.tasks)>=2:self.target_parallel=min(self.recommended.get('tested_max_concurrency',self.recommended['max_concurrency']),max(2,self.target_parallel+2))
        elif self.target_parallel==0:self.target_parallel=2
        else:self.target_parallel=2
    def poll(self):
        for t in self.tasks:
            if t['status']!='running':continue
            try:os.waitpid(t.get('pid',0),os.WNOHANG)
            except ChildProcessError:pass
            if alive(t):continue
            out=Path(t['output']);result=read(out/'result.json')
            if result:t.update(status='complete',result=result,finished=time.time())
            else:
                error=read(out/'failure.json',dict(error='Process ended without result'))
                if t['attempt']<2 and time.time()<self.end-600:
                    if 'OutOfMemory' in error.get('error','')or 'out of memory'in error.get('error','').lower():t['config']['batch_size']=max(4,t['config']['batch_size']//2)
                    t.update(status='queued',previous_error=error)
                else:t.update(status='failed',error=error,finished=time.time())
            if t['id']in self.handles:self.handles.pop(t['id']).close()
            self.save()
    def launch(self):
        n=sum(t['status']=='running'for t in self.tasks)
        # Newer cohorts first; prevent repeatedly searching an obsolete tiny cohort.
        queue=sorted([t for t in self.tasks if t['status']=='queued'],key=lambda t:(t['role']=='development',-next(c['count']for c in self.cohorts if c['id']==t['cohort']),t['id']))
        if not queue or n>=self.target_parallel:return
        devices=self.available_gpus()
        if not devices:return
        for t in queue[:max(0,self.target_parallel-n)]:
            counts={d:sum(x['status']=='running'and str(x.get('physical_gpu','0'))==d for x in self.tasks)for d in devices};gpu=min(devices,key=lambda d:counts[d]);t['physical_gpu']=gpu
            previous=Path(t['output'])if t.get('output')else None
            t['attempt']+=1;out=self.root/'trials'/t['id']/('attempt_%02d'%t['attempt']);out.mkdir(parents=True,exist_ok=True);t['output']=str(out)
            if previous is not None and (previous/'last.pt').exists():
                for name in ('last.pt','best.pt','training.json'):
                    if(previous/name).exists():shutil.copy2(previous/name,out/name)
            spec=dict(data=t['data'],train=t['train'],development=t['development'],config=t['config'],output=str(out),root=str(self.root),deadline=self.end-120,fixed_epochs=t.get('fixed_epochs'));write(out/'spec.json',spec)
            f=(out/'worker.log').open('a');p=subprocess.Popen([os.sys.executable,'-u','-m','recovery_temporal.train','--spec',str(out/'spec.json')],cwd=os.getcwd(),env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),DARD_CPU_THREADS='2'),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);self.handles[t['id']]=f;t.update(status='running',pid=p.pid,birth=proc_birth(p.pid),launched=time.time());self.save()
    def advance(self):
        latest=max([c['count']for c in self.cohorts]+[0])
        for c in self.cohorts:
            rows=[t for t in self.tasks if t['cohort']==c['id']];pending=[t for t in rows if t['status']in ('queued','running')]
            if pending:continue
            completed=[t for t in rows if t['status']=='complete'and t['role']=='development']
            if not completed:c['phase']='failed';continue
            # Fair finite budget: 1 screening per method, then 2 candidates each per round, not thousands legacy searches.
            if c['phase']in ('screen','search'):
                best=min(t['result']['recovery_rmse']for t in completed)
                if best<c['best']*.995:c['best']=best;c['no_improvement']=0
                else:c['no_improvement']+=1
                if c['count']==latest and c['search_round']<6 and c['no_improvement']<3 and len(self.tasks)<180 and time.time()<self.end-1800:
                    rng=random.Random(7121+c['count']*100+c['search_round']);c['phase']='search';c['search_round']+=1
                    # One candidate per branch/round, with identical bounded budget; weak branches stop after 3 nonimproving rounds.
                    for method in ('B1','B2','B3','B4','B5','B6','B7'):
                        branch=[t for t in completed if t['method']==method and 'no_'not in t['name']];scores=[t['result']['recovery_rmse']for t in branch]
                        if len(scores)>=4 and min(scores[-3:])>=min(scores[:-3])*.995:continue
                        cfg=config(method,self.recommended);cfg.update(learning_rate=10**rng.uniform(-4,-2.7),weight_decay=10**rng.uniform(-5,-1),dropout=rng.choice([.1,.2,.3]))
                        if method not in ('B1','B2','B3'):cfg.update(d_model=rng.choice([64,128]),num_heads=rng.choice([4,8]),num_layers=rng.choice([2,4]),ff_multiplier=rng.choice([2,4]))
                        if method in ('B5','B6','B7'):cfg.update(w_velocity=rng.choice([.1,.3,1.]),w_position=rng.choice([.3,1.,3.,10.]))
                        if method in ('B6','B7'):cfg.update(w_recovery=rng.choice([.03,.1,.3]),w_smooth=rng.choice([0.,.001,.003]))
                        self.add(c,method+'_search%02d'%c['search_round'],cfg)
                    self.save();continue
                # Freeze hyperparameters from internal dev; validate all methods once and best temporal candidates in all 5 seeds.
                c['phase']='review';ranked=[]
                for method in ('B1','B2','B3','B4','B5','B6','B7'):
                    candidates=[t for t in completed if t['method']==method and 'no_'not in t['name']]
                    if not candidates:continue
                    winner=min(candidates,key=lambda t:t['result']['recovery_rmse']+.03*t['result']['worst_trajectory']);ranked.append(winner)
                    self.add(c,method+'_review',winner['config'],role='review',fixed=max(1,winner['result']['best_epoch']))
                temporal=sorted([t for t in ranked if t['method']in ('B4','B5','B6','B7')],key=lambda t:t['result']['recovery_rmse'])
                # Only candidates that actually improve matched physical model receive extra seeds.
                for winner in temporal[:2]:
                    if winner['result']['improvement_over_physics_percent']<=0:continue
                    for seed in SEEDS[1:]:self.add(c,winner['method']+'_review',dict(winner['config'],seed=seed),role='review',fixed=max(1,winner['result']['best_epoch']))
                # Equal multi-seed comparison for scalar controls when a temporal method has benefit.
                if any(t['result']['improvement_over_physics_percent']>0 for t in temporal[:2]):
                    for winner in [t for t in ranked if t['method']in ('B1','B2','B3')]:
                        for seed in SEEDS[1:]:self.add(c,winner['method']+'_review',dict(winner['config'],seed=seed),role='review',fixed=max(1,winner['result']['best_epoch']))
                self.save()
            elif c['phase']=='review':c['phase']='complete';self.save()
            elif c['phase']=='complete'and not c.get('loss_refined')and c['count']==latest:
                c['loss_refined']=True;c['phase']='refinement'
                for method in ('B6','B7'):
                    candidates=[t for t in completed if t['method']==method and 'no_'not in t['name']]
                    if not candidates:continue
                    winner=min(candidates,key=lambda t:t['result']['recovery_rmse'])
                    for i,(wv,wp)in enumerate(((1.,3.),(.3,3.),(.3,10.))):self.add(c,method+'_loss_refine%02d'%i,dict(winner['config'],w_velocity=wv,w_position=wp))
                self.save()
            elif c['phase']=='refinement':c['phase']='complete';self.save()
    def report(self):
        # Rendering and CSV aggregation run in a separate CPU process; GPU launches keep moving.
        if getattr(self,'report_process',None) is not None and self.report_process.poll() is None:return
        with (self.root/'report_runner.log').open('a')as f:
            self.report_process=subprocess.Popen([os.sys.executable,'-m','recovery_temporal.report','--root',str(self.root)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        self.last_report=time.time()
    def run(self):
        while not self.stop and not(self.root/'STOP').exists()and time.time()<self.end-120:
            try:
                self.snapshot();self.poll();self.advance()
                self.state['phase']='training'if any(t['status']in ('queued','running')for t in self.tasks)else'waiting_for_new_data'
                if time.time()-self.last_monitor>=60:self.progress()
                if time.time()<self.end-600:self.launch()
                if time.time()-self.last_report>=300:self.report()
                final=[c for c in self.cohorts if c['final_collection']]
                if final and all(c['phase']in ('complete','failed')for c in final)and not any(t['status']in ('queued','running')for t in self.tasks):self.state['phase']='finished_saturated';break
            except Exception:write(self.root/'scheduler_error.json',dict(error=traceback.format_exc(),time=time.time()));time.sleep(30)
            time.sleep(1)
        for t in self.tasks:
            if t['status']=='running'and alive(t):os.kill(t['pid'],signal.SIGTERM);t['status']='budget_interrupted';t['note']='last.pt preserved for resume'
        self.state['phase']='finished_saturated'if self.state.get('phase')=='finished_saturated'else('finished_budget'if time.time()>=self.end-120 else'stopped_by_user');self.save();self.report();self.progress()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source',required=True);a=p.parse_args();Scheduler(a.root,a.source).run()
