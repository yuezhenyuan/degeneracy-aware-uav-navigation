"""Independent GPU daemon: sealed internal search, multi-seed review, continuous experiments."""
import argparse,copy,datetime,fcntl,gc,json,os,random,shutil,signal,sqlite3,subprocess,time,traceback,threading
from pathlib import Path
import numpy as np
import torch
from .common import read,write,csvwrite,digest,stopped
from .engine import BASE,load,internal_split,train,metrics,aggregate,score

SEEDS=[7,17,42,100,2026]
METHODS=['E0','E1','E2','E3','E4','E5','E6','MLP','PURE','GRU','NO_CROSS']

def config(method,extra=None):
    c=dict(BASE);c['method']=method
    if method=='E1':c['balanced']=True
    if method=='E2':c['direction_weight']=.1
    if method=='E3':c['amplitude_weight']=True
    if method=='E4':c['dual']=True
    if method=='E5':c['confidence']=True
    if method=='E6':c.update(dict(balanced=True,direction_weight=.1,amplitude_weight=True) if extra is None else extra)
    if method=='MLP':c['architecture']='mlp'
    if method=='PURE':c['pure']=True
    if method=='GRU':c['architecture']='gru'
    if method=='NO_CROSS':c['architecture']='no_cross'
    return c

def sample(method,trial,extra=None):
    rng=random.Random(730031+trial*7919);c=config(method,extra)
    c.update(d_model=rng.choice([16,32,64]),num_heads=rng.choice([2,4,8]),num_layers=rng.choice([1,2,3]),dropout=rng.uniform(.05,.35),learning_rate=10**rng.uniform(-5,np.log10(.003)),weight_decay=10**rng.uniform(-6,-1),batch_size=rng.choice([4,8,16,32]),huber_delta=rng.choice([.2,.5,1.]),history_seconds=rng.choice([10,20,40,60]))
    if method in ('E2','E6'):c['direction_weight']=rng.uniform(0,1)
    assert c['d_model']%c['num_heads']==0
    return c

class Runner:
    def __init__(self,root,legacy,incoming):
        self.root=Path(root);self.legacy=Path(legacy);self.incoming=Path(incoming);self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'runner.lock').open('a+');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.start=read(self.root/'state.json').get('started',time.time());self.state=read(self.root/'state.json',dict(started=self.start,phase='initializing',completed=0,failed=0))
        self.stop=False;self.db=sqlite3.connect(self.root/'search.sqlite3',check_same_thread=False);self.db.execute('CREATE TABLE IF NOT EXISTS trials(id TEXT PRIMARY KEY,cohort TEXT,method TEXT,status TEXT,config TEXT,metrics TEXT,error TEXT)');self.db.commit()
        self.rows=read(self.root/'trials.json',[]);self.current={};self.snapshot=None;self.study=None
        try:
            import optuna
            self.optuna=optuna;self.search_kind='Optuna TPE'
        except ImportError:self.optuna=None;self.search_kind='seeded random search + development-set successive elimination (Optuna unavailable)'
        write(self.root/'protocol.json',dict(search=self.search_kind,test_sealed=True,search_split='whole-trajectory internal 80/20 of original TRAIN only',original_validation_policy='at most two predefined uniform review batches; no review metrics feed back into search',original_baselines=dict(A=2.2887548743,B=.8979861724,C=.7346703964,D=.7217006523),physical_trigger='20 frames',report_at='2026-12-21T08:00:00+08:00',hard_stop=None,latest_user_instruction='Keep optimizing until user STOP; 08:00 is a report checkpoint',seeds=SEEDS,reference_targets=dict(recovery_rmse=.5,full_rmse=.8,endpoint=.3),resource_reserve_gib=50))
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,self.signal)
        self.monitor=threading.Thread(target=self.monitor_loop,daemon=True);self.monitor.start()
    def signal(self,*_):self.stop=True
    def stopping(self):return self.stop or stopped(self.root)
    def gpu(self):
        try:
            v=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=8).strip().splitlines()
            return[v.split(', ')for v in v]
        except Exception as e:return dict(error=str(e))
    def monitor_loop(self):
        while not self.stop:
            try:
                update=dict(self.state,**self.current,updated=time.time(),gpu=self.gpu(),elapsed_s=time.time()-self.start,remaining_to_report_s=max(0,datetime.datetime(2026,12,21,tzinfo=datetime.timezone.utc).timestamp()-time.time()),will_continue_after_report=True)
                write(self.root/'progress.json',update);write(self.root/'state.json',self.state)
            except Exception:pass
            time.sleep(60)
    def callback(self,data):self.current.update(data)
    def resource_wait(self):
        while not self.stopping():
            free=shutil.disk_usage(self.root).free/1024**3
            foreign=False
            try:
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=8)
                uuid=self.gpu()[0][1]
                for line in apps.strip().splitlines():
                    p,u=[x.strip()for x in line.split(',')]
                    if u==uuid and int(p)!=os.getpid():foreign=True
            except Exception:pass
            if free>=50 and not foreign:return
            self.state.update(phase='resource_wait',resource_reason='other GPU process'if foreign else'disk reserve');time.sleep(60)
    def trial(self,cohort,method,c,trainset,devset,name=None,fixed=None):
        ident=name or'%s_%s_%05d'%(cohort,method,len(self.rows)+1);out=self.root/'trials'/ident
        previous=next((r for r in self.rows if r['id']==ident),None)
        if previous is not None:return previous
        self.resource_wait()
        if self.stopping():return None
        self.state.update(phase='stability_review'if fixed else'training',current_trial=ident,cohort=cohort);self.current={};start=time.time();error=None;result=None
        for attempt in range(2):
            attempt_path=out/('attempt_%02d'%(attempt+1))
            try:
                # Coarse successive elimination after 25 epochs, based only on internal development.
                completed=[r['metrics']['score']for r in self.rows if r.get('status')=='complete'and r['cohort']==cohort and r.get('role')!='review']
                threshold=float(np.quantile(completed,.8)*1.3)if len(completed)>=20 else None
                result=train(trainset,devset,c,attempt_path,'cuda',self.root,self.callback,fixed_epochs=fixed,prune_limit=None if fixed else threshold)
                break
            except torch.cuda.OutOfMemoryError:
                error=traceback.format_exc();write(attempt_path/'failure.json',dict(error=error,kind='OOM',batch_size=c['batch_size']));c=dict(c,batch_size=max(1,c['batch_size']//2));gc.collect();torch.cuda.empty_cache()
            except Exception:
                error=traceback.format_exc();write(attempt_path/'failure.json',dict(error=error));gc.collect();torch.cuda.empty_cache()
                if attempt==0:time.sleep(1)
        row=dict(id=ident,cohort=cohort,method=method,status='complete'if result else'failed',config=c,metrics=result or{},error=error if not result else None,directory=str(attempt_path),seconds=time.time()-start,role='review'if fixed else'development_search')
        self.rows.append(row);write(self.root/'trials.json',self.rows)
        self.db.execute('INSERT OR REPLACE INTO trials VALUES(?,?,?,?,?,?,?)',(ident,cohort,method,row['status'],json.dumps(c),json.dumps(row['metrics']),row['error']));self.db.commit()
        self.state.update(completed=sum(r['status']=='complete'for r in self.rows),failed=sum(r['status']=='failed'for r in self.rows))
        self.summaries();return row
    def summaries(self):
        compact=[]
        for r in self.rows:
            compact.append(dict(id=r['id'],cohort=r['cohort'],method=r['method'],status=r['status'],role=r['role'],seed=r['config']['seed'],config=json.dumps(r['config'],sort_keys=True),**r['metrics']))
        csvwrite(self.root/'all_trials.csv',compact)
        csvwrite(self.root/'ablation_results.csv',[r for r in compact if r['role']=='development_search'and'_ablation_'in r['id']])
        eligible=[r for r in self.rows if r['status']=='complete'and r['role']!='review']
        if eligible:
            # Do not compare scores across estimator versions as if they were the same benchmark.
            bests={}
            for cohort in {r['cohort']for r in eligible}:
                candidates=[r for r in eligible if r['cohort']==cohort];best=min(candidates,key=lambda r:r['metrics']['score']);bests[cohort]=dict(id=best['id'],metrics=best['metrics'],method=best['method'])
            self.state['best_by_cohort']=bests
            if self.snapshot in bests:self.state['best']=bests[self.snapshot]
        write(self.root/'progress.json',dict(self.state,**self.current,updated=time.time(),gpu=self.gpu()))
    def ablations(self,cohort,tr,dev):
        baseline=None;effective={}
        for method in METHODS:
            if method=='E6':
                flags={}
                if effective.get('E1'):flags['balanced']=True
                if effective.get('E2'):flags['direction_weight']=.1
                if effective.get('E3'):flags['amplitude_weight']=True
                if effective.get('E4'):flags['dual']=True
                if effective.get('E5'):flags['confidence']=True
                self.state['effective_combination']=flags;c=config('E6',flags)
            else:c=config(method)
            row=self.trial(cohort,method,c,tr,dev,name=cohort+'_ablation_'+method)
            if row and row['status']=='complete':
                if method=='E0':baseline=row['metrics']['score']
                elif baseline is not None:effective[method]=row['metrics']['score']<baseline*.98
            if self.stopping():return
        write(self.root/('effective_'+cohort+'.json'),dict(flags=self.state.get('effective_combination',{}),development_effective=effective))
    def random_trials(self,cohort,tr,dev,budget):
        done=[r for r in self.rows if r['cohort']==cohort and'_search_'in r['id']]
        for j in range(len(done),budget):
            if self.stopping():break
            method=METHODS[j%len(METHODS)];c=sample(method,j+int(digest(cohort)[:6],16),read(self.root/('effective_'+cohort+'.json')).get('flags'))
            trial=None
            if self.optuna is not None:
                if self.study is None or self.study.study_name!=cohort:
                    self.study=self.optuna.create_study(study_name=cohort,storage='sqlite:///'+str(self.root/'optuna.sqlite3'),sampler=self.optuna.samplers.TPESampler(seed=7),load_if_exists=True,direction='minimize')
                trial=self.study.ask();c.update(d_model=trial.suggest_categorical('d_model',[16,32,64]),num_heads=trial.suggest_categorical('num_heads',[2,4,8]),num_layers=trial.suggest_int('num_layers',1,3),dropout=trial.suggest_float('dropout',.05,.35),learning_rate=trial.suggest_float('learning_rate',1e-5,.003,log=True),weight_decay=trial.suggest_float('weight_decay',1e-6,.1,log=True),batch_size=trial.suggest_categorical('batch_size',[4,8,16,32]),huber_delta=trial.suggest_categorical('huber_delta',[.2,.5,1.]),history_seconds=trial.suggest_categorical('history_seconds',[10,20,40,60]))
                if method in ('E2','E6'):c['direction_weight']=trial.suggest_float('direction_weight',0,1)
            row=self.trial(cohort,method,c,tr,dev,name=cohort+'_search_%04d'%j)
            if trial is not None and row:
                self.study.tell(trial,row['metrics']['score']if row['status']=='complete'else float('inf'))
    def stable_candidates(self,cohort,tr,dev):
        candidates=[r for r in self.rows if r['cohort']==cohort and r['status']=='complete'and r['role']!='review'and'_stability_'not in r['id']and r['method'].startswith('E')and r['method']!='E0']
        ranked=sorted(candidates,key=lambda r:r['metrics']['score']);selected=[];seen=set()
        for r in ranked:
            key=digest(r['config'])
            if key in seen:continue
            seen.add(key);selected.append(r)
            if len(selected)==5:break
        stable=[]
        for n,r in enumerate(selected):
            results=[]
            for seed in SEEDS:
                row=self.trial(cohort,r['method'],dict(r['config'],seed=seed),tr,dev,name=cohort+'_stability_%02d_seed%d'%(n,seed))
                if row and row['status']=='complete':results.append(row)
            if results:
                values=[x['metrics']['score']for x in results];stable.append(dict(candidate=r['id'],config=r['config'],mean_score=float(np.mean(values)),std_score=float(np.std(values)),mean_recovery=float(np.mean([x['metrics']['recovery_rmse']for x in results])),epoch=int(np.median([x['metrics']['best_epoch']for x in results])),runs=[x['id']for x in results]))
            if self.stopping():break
        stable.sort(key=lambda r:r['mean_score']+.1*r['std_score']);write(self.root/('stable_'+cohort+'.json'),stable);return stable
    def review(self,cohort,fulltrain,heldout,tr,dev,tag):
        if read(self.root/('review_'+tag+'.json')).get('complete'):return
        stable=self.stable_candidates(cohort,tr,dev)
        if not stable or self.stopping():return
        configs=[('E_selected_'+str(i+1),r['config'],max(1,r['epoch']))for i,r in enumerate(stable[:3])]
        for method in ('MLP','E0','PURE','GRU','NO_CROSS'):
            rows=[r for r in self.rows if r['cohort']==cohort and r['method']==method and r['status']=='complete'and r['role']!='review']
            if not rows:continue
            best=min(rows,key=lambda r:r['metrics']['score']);configs.append((method,best['config'],max(1,best['metrics']['best_epoch'])))
        baselines={m:[metrics(e,0. if m=='A'else float(e['c_phy']))for e in heldout]for m in ('A','B')}
        write(self.root/('baselines_'+tag+'.json'),dict(cohort=cohort,rows=baselines))
        output=[]
        for name,c,epochs in configs:
            for seed in SEEDS:
                row=self.trial(cohort,name,dict(c,seed=seed),fulltrain,heldout,name=cohort+'_review_'+tag+'_'+name+'_seed%d'%seed,fixed=epochs)
                if row:output.append(row)
                if self.stopping():break
        if self.stopping():return
        write(self.root/('review_'+tag+'.json'),dict(complete=len(output)==len(configs)*len(SEEDS),cohort=cohort,independent_review=True,selection_uses_review=False,selected_by='internal-development multi-seed mean + robustness',runs=[r['id']for r in output]))
        if output:
            # Export the internal-development winner, seed 7. Never pick the best heldout seed.
            winner=next((r for r in output if r['method']=='E_selected_1'and r['config']['seed']==7 and r['status']=='complete'),None)
            if winner:
                shutil.copy2(Path(winner['directory'])/'best.pt',self.root/'best_model.pt');write(self.root/'best_config.yaml',winner['config']) # JSON is valid YAML 1.2.
                self.state['exported_model']=dict(id=winner['id'],cohort=cohort,config=winner['config'],review_metrics=winner['metrics'])
            self.navigation_gate(cohort,output)
            self.final_artifacts()
    def navigation_gate(self,cohort,output):
        """Independent review is only a safety gate, never a weight-selection score."""
        chosen=[r for r in output if r["method"]=="E_selected_1" and r["status"]=="complete"]
        mlp=[r for r in output if r["method"]=="MLP" and r["status"]=="complete"]
        passed=False; averages={}
        if len(chosen)==5 and len(mlp)==5:
            averages={k:float(np.mean([r["metrics"][k] for r in chosen])) for k in ("recovery_rmse","full_rmse","endpoint","worse_count")}
            passed=(cohort.startswith("new_") and averages["recovery_rmse"]<=.5 and averages["full_rmse"]<=.8 and averages["endpoint"]<=.3 and averages["worse_count"]<=1 and averages["recovery_rmse"]<.95*np.mean([r["metrics"]["recovery_rmse"] for r in mlp]))
        previous=read(self.root/"navigation_request.json")
        if not previous.get("passed"):
            write(self.root/"navigation_request.json",dict(passed=bool(passed),cohort=cohort,checkpoint=str(self.root/"best_model.pt"),metrics=averages,reason="Requires current-estimator cohort, five seeds, target errors and advantage over matched MLP; no test data",created=time.time()))
    def final_artifacts(self):
        try:
            from .reporting import generate
            generate(self.root,self.rows,self.state)
        except Exception:write(self.root/'report_error.json',dict(error=traceback.format_exc()))
    def run(self):
        legacy_train=load(self.legacy,'train');legacy_val=load(self.legacy,'validation');tr,dev=internal_split(legacy_train)
        write(self.root/'legacy_internal_split.json',dict(train=[e['meta']['run_id']for e in tr],development=[e['meta']['run_id']for e in dev],sealed_validation=[e['meta']['run_id']for e in legacy_val],test_opened=False))
        self.snapshot='legacy';self.ablations('legacy',tr,dev);self.random_trials('legacy',tr,dev,150);self.review('legacy',legacy_train,legacy_val,tr,dev,'legacy_initial')
        snapshots=list((self.root/'snapshots').glob('new_*_g*'))
        generation=max([int(p.name.rsplit('_g',1)[1])for p in snapshots]+[0]);last_new=max([sum(e['split']=='train'for e in read(p/'events.json',[]))for p in snapshots]+[0]);extra=max(150,sum(r['cohort']=='legacy'and '_search_'in r['id']for r in self.rows));morning_done=(self.root/'MORNING_REPORT_COMPLETE').exists();report_time=datetime.datetime(2026,12,21,tzinfo=datetime.timezone.utc).timestamp()
        while not self.stopping():
            # Incremental data stays in a separate estimator cohort; never silently mixes legacy/new versions.
            index=read(self.incoming/'events.json',[]);versions=sorted({r.get('estimator_version','unknown')for r in index})
            candidate=None
            for version in versions:
                subset=[r for r in index if r.get('estimator_version','unknown')==version]
                train_count=sum(r['split']=='train'for r in subset);val_count=sum(r['split']=='validation'for r in subset)
                if train_count>=20 and val_count>=5 and (train_count-last_new>=40 or last_new==0):candidate=(version,subset,train_count)
            if candidate is not None:
                version,subset,last_new=candidate;generation+=1;cohort='new_'+version+'_g%02d'%generation;dest=self.root/'snapshots'/cohort;(dest/'events').mkdir(parents=True,exist_ok=True)
                for m in subset:shutil.copy2(self.incoming/'events'/(m['id']+'.npz'),dest/'events'/(m['id']+'.npz'))
                write(dest/'events.json',subset);full=load(dest,'train');held=load(dest,'validation');nt,nd=internal_split(full);self.snapshot=cohort
                self.ablations(cohort,nt,nd);self.random_trials(cohort,nt,nd,100);self.review(cohort,full,held,nt,nd,cohort)
            else:
                # Unique configurations only; never just increases epochs of the same model.
                self.snapshot='legacy';self.random_trials('legacy',tr,dev,extra+22);extra+=22
            if time.time()>=report_time-1800 and not morning_done:
                self.review('legacy',legacy_train,legacy_val,tr,dev,'legacy_morning');self.final_artifacts();write(self.root/'MORNING_REPORT_COMPLETE',dict(time=time.time(),continued_by_latest_user_instruction=True));morning_done=True
            self.final_artifacts();time.sleep(5)
        self.state['phase']='stopped_by_user';self.final_artifacts();write(self.root/'progress.json',dict(self.state,updated=time.time()));self.stop=True

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--legacy',required=True);p.add_argument('--incoming',required=True);a=p.parse_args();Runner(a.root,a.legacy,a.incoming).run()
