"""Frozen 300-flight plan, existing isolated worker, pilot gate, verified remote archive."""
import argparse,copy,json,math,os,random,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from .common import read,write,digest,sha,stopped

SERVER='yunqi@192.168.111.183'
SSH=['ssh','-A','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostKeyAlias=192.168.111.182',SERVER]
REMOTE='/home/yunqi/DARD-Nav/recovery_overnight_20261220_002'

def plan(root):
    from data_collection.common import WORKSPACE
    from data_collection.motion import segments,validate,sample
    from data_collection.plan import motion_identity
    settings=read(WORKSPACE/'data_collection/configs/settings.json');settings['runtime'].update(master_port=11644,reserve_free_gib=8.,max_attempts=2)
    rng=random.Random(2026122002);runs=[]
    for i in range(300):
        split='validation'if i%5==4 else'train';kind='mixed'if i%2==0 else'turn_mixed'
        speed=('low','medium','high')[i%3];v=settings['motion']['speed_mps'][speed]
        m=dict(speed_tier=speed,speed_mps=v,process=settings['motion']['processes'][(i//2)%3],distance_m=rng.uniform(30,38),heading_degrees=([0,45,90,15,75]if split=='train'else[30,60,22.5,67.5])[i% (5 if split=='train'else 4)],initial_lateral_m=rng.uniform(-.3,.3),initial_height_m=rng.uniform(1.25,1.75),dwell_s=2,post_dwell_s=7)
        m['segments']=segments(m['process'],v,m['distance_m'],.095);m['duration_s']=sum(s['duration_s']for s in m['segments'])
        m['yaw']=dict(degrees=(1 if i%4<2 else-1)*rng.uniform(15,30)if kind=='turn_mixed'else 0.,start_s=rng.uniform(6,12),duration_s=rng.uniform(18,26))
        m['extra']=dict(roll_degrees=rng.uniform(-2,2)if i%3 else 0.,pitch_degrees=rng.uniform(-2,2)if i%4 else 0.,lateral_m=rng.uniform(-.16,.16)if i%3==1 else 0.,start_s=rng.uniform(8,16),duration_s=rng.uniform(20,28))
        target=(8,14,20)[(i//3)%3];m.update(weak_duration_tier=('short','medium','long')[(i//3)%3],weak_duration_target_s=target)
        scene=dict(settings['scene'],kind=kind,pillars=True,spacing=(3.,4.,5.)[(i//5)%3],pillar_start=min(m['distance_m']-8,15+sample(m,m['dwell_s']+target)[0]),pillar_end=1e9)
        profile='ideal'if i%20==0 else('low','current','high')[(i//2)%3];p=settings['sensor']['profiles'][profile]
        noise={k:p[k]for k in ('acc_sigma','gyro_sigma','acc_rw','gyro_rw')}
        for k in ('acc_bias','gyro_bias'):noise[k]=[(1 if(i+j)%2 else-1)*rng.uniform(*p[k+'_abs'])for j in range(3)]
        noise.update(profile=profile,seed=rng.randrange(1,2**31),bias_seed=rng.randrange(1,2**31))
        r=dict(run_id='n44_%s_%s_%03d'%(kind,split,i+1),split=split,scene=scene,motion=m,noise=noise,motion_seed=rng.randrange(1,2**31))
        r['group_id']=motion_identity(r);r['config_hash']=digest(r);validate(m,settings['motion']);runs.append(r)
    assert len({r['group_id']for r in runs})==300
    full=dict(schema_version=1,plan_id='recovery_overnight_20261220_002',sampler_seed=2026122002,settings_hash=digest(settings),runs=runs)
    return settings,full

def extract(directory,dest,version):
    import rosbag
    from scipy.spatial.transform import Rotation
    from learning_compensation.data.ros_messages import audit_values,imu_row,odom_row
    from recovery_learning.data import extract_inputs,vec
    spec=read(directory/'spec.json');top=spec['config']['topics'];a=[];it=[];im=[]
    with rosbag.Bag(str(directory/'sensors.bag'))as b:
        for topic,m,_ in b.read_messages(topics=[top['audit'],top['imu']]):
            t=m.header.stamp.to_sec()
            if topic==top['audit']:d=audit_values(m);d['stamp']=t;a.append(d)
            else:it.append(t);im.append(imu_row(m))
    ev,episodes,rejected=extract_inputs(a,np.array(it),np.array(im),trigger='fixed20')
    write(directory/'event_quality.json',dict(complete_events=len(episodes),valid_events=len(ev),rejected=rejected,accuracy_used_for_rejection=False))
    if not ev:return []
    tt=[];truth=[]
    with rosbag.Bag(str(directory/'sensors.bag'))as b:
        for _,m,_ in b.read_messages(topics=[top['truth']]):tt.append(m.header.stamp.to_sec());truth.append(odom_row(m)[:3])
    tt=np.array(tt);truth=np.array(truth);t=np.array([r['stamp']for r in a])
    if tt[0]>t[0]or tt[-1]<t[-1]or np.max(np.diff(tt))>.05:raise ValueError('Truth alignment coverage')
    tr=spec['config']['truth_to_estimate'];truth=truth@Rotation.from_quat(tr['rotation_xyzw']).as_matrix().T+tr['translation_m']
    errors=vec(a,'post_position_')-np.column_stack([np.interp(t,tt,truth[:,j])for j in range(3)])
    result=[]
    # One independent event per trajectory. Remaining events are kept in the quality log, never split across sets.
    event=ev[0];meta=event.pop('meta');u=np.array(meta['direction']);k=meta['trigger'];ident=spec['run']['run_id']+'_event_00'
    dest.mkdir(parents=True,exist_ok=True);path=dest/(ident+'.npz')
    np.savez_compressed(path,**event,label=np.float32(-errors[k]@u-meta['c_phy']),errors=errors,stamps=t,direction=u,trigger=np.int64(k),recovery_index=np.int64(meta['recovery']),c_phy=np.float32(meta['c_phy']))
    result.append(dict(id=ident,run_id=spec['run']['run_id'],split=spec['run']['split'],scene=spec['run']['scene']['kind'],group_id=spec['run']['group_id'],estimator_version=version,feature_sha256=sha(path),**meta))
    return result

def mirror(root,directory=None):
    remote=REMOTE+'/collection/'
    if directory is not None:
        relative=directory.relative_to(root);target=remote+str(relative.parent)+'/'
        subprocess.run(SSH+['mkdir -p '+target],check=True,timeout=15)
        subprocess.run(['rsync','-a','--partial','--timeout=30','-e','ssh -o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=192.168.111.182',str(directory),SERVER+':'+target],check=True,timeout=240)
        bag=directory/'sensors.bag'
        if bag.exists():
            expected=sha(bag);remote_path=remote+str(relative/'sensors.bag')
            actual=subprocess.check_output(SSH+['sha256sum '+remote_path],text=True,timeout=120).split()[0]
            if actual!=expected:raise ValueError('Remote raw bag checksum mismatch')
            write(directory/'remote_verified.json',dict(path=remote_path,sha256=expected,verified_at=time.time()))
    subprocess.run(SSH+['mkdir -p '+REMOTE+'/incoming/events'],check=True,timeout=15)
    subprocess.run(['rsync','-a','--partial','--timeout=20','-e','ssh -o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=192.168.111.182',str(root/'events')+'/',SERVER+':'+REMOTE+'/incoming/events/'],check=True,timeout=120)
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostKeyAlias=192.168.111.182',str(root/'events.json'),SERVER+':'+REMOTE+'/incoming/events.next.json'],check=True,timeout=30)
    subprocess.run(SSH+['mv '+REMOTE+'/incoming/events.next.json '+REMOTE+'/incoming/events.json'],check=True,timeout=15)

def reclaim_own_verified(root):
    # Serialize the collector/archive daemon; recheck the REMOTE copy immediately before unlink.
    import fcntl
    with (root/'archive_reclaim.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for marker in sorted((root/'runs').glob('*/attempt_*/remote_verified.json')):
            if shutil.disk_usage(root).free>=9*1024**3:break
            bag=marker.parent/'sensors.bag';evidence=read(marker)
            try:
                if not bag.exists() or sha(bag)!=evidence['sha256']:continue
                actual=subprocess.check_output(SSH+['sha256sum '+evidence['path']],text=True,timeout=120).split()[0]
                if actual!=evidence['sha256']:continue
                bag.unlink()
                write(marker.parent/'local_archived.json',dict(reason='New temp copy reclaimed after fresh remote SHA256 verification',remote=evidence))
            except FileNotFoundError:continue
            except Exception as error:write(root/'archive_reclaim_error.json',dict(error=str(error),time=time.time()))

def run(root):
    from data_collection.common import WORKSPACE
    from data_collection.runner import provenance,build_manifest,preflight
    from data_collection.processes import emergency_cleanup,start_ticks,same_process
    import fcntl
    root=Path(root);root.mkdir(parents=True,exist_ok=True);mutex=(root/'collector.lock').open('a+');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (root/'manifest.json').exists():settings=read(root/'settings.json');full=read(root/'manifest.json')
    else:settings,full=plan(root);write(root/'settings.json',settings);write(root/'manifest.json',full)
    ver=provenance(settings,full)
    for name in ('common.py','kinematics.py','sensor.py','worker.py'):
        rel='recovery_overnight/'+name;ver['collection_source_sha256'][rel]=sha(WORKSPACE/rel)
    ver['id']=digest({k:v for k,v in ver.items()if k not in ('id','git_status')})
    if (root/'dataset_lock.json').exists():
        old=read(root/'dataset_lock.json')
        if old['id']!=ver['id']:raise ValueError('Frozen source/config changed; explicit new collection version required')
        ver=old
    else:write(root/'dataset_lock.json',ver)
    version=digest(dict(estimator=ver['estimator'],parameters=read(WORKSPACE/'learning_compensation/configs/corridor.json')['estimator']['required_ros_params']))[:16]
    root_events=root/'events';root_events.mkdir(exist_ok=True);events=read(root/'events.json',[]);records=read(root/'collection_records.json',[]);start=time.time();stop=False
    def handle(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,handle);signal.signal(signal.SIGINT,handle)
    for ordinal,r in enumerate(full['runs']):
        if stop or stopped(root.parent):break
        if any(x['run_id']==r['run_id']and x.get('finished')for x in records):continue
        if ordinal==10:
            pilot=records[:10];good=sum(x.get('raw_ok',False)for x in pilot);valid=sum(x.get('valid_events',0)>0 for x in pilot)
            write(root/'pilot_gate.json',dict(total=len(pilot),raw_ok=good,valid_events=valid,passed=good>=8 and valid>=7))
            if good<8 or valid<7:
                write(root/'collection_progress.json',dict(phase='pilot_gate_failed',reason='Retained evidence; training on existing data continues',pilot=read(root/'pilot_gate.json')));return
        reclaim_own_verified(root)
        try:preflight(root,settings,[r])
        except Exception as error:
            write(root/'collection_progress.json',dict(phase='resource_wait',error=str(error),valid_events=len(events)));time.sleep(60)
            if shutil.disk_usage(root).free<8*1024**3:continue
        folder=root/'runs'/r['run_id'];folder.mkdir(parents=True,exist_ok=True);success=False;quality=dict(run_id=r['run_id'],finished=False,raw_ok=False,valid_events=0,status='previous_attempts_exhausted')
        for attempt in range(1,3):
            directory=folder/('attempt_%03d'%attempt)
            if (directory/'result.json').exists():continue
            directory.mkdir(exist_ok=True);base=read(WORKSPACE/'learning_compensation/configs/corridor.json');manifest=build_manifest(r,base,ver)
            write(directory/'manifest.json',manifest);write(directory/'spec.json',dict(run=r,settings=settings,config=manifest['config'],provenance=ver))
            write(root/'collection_progress.json',dict(phase='pilot'if ordinal<10 else'collecting',run_id=r['run_id'],ordinal=ordinal+1,total=300,attempt=attempt,valid_events=len(events),elapsed_s=time.time()-start,output=str(directory)))
            with (directory/'worker.log').open('a')as log:
                p=subprocess.Popen([sys.executable,'-m','recovery_overnight.worker','--spec',str(directory/'spec.json')],cwd=str(WORKSPACE),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);identity=dict(pid=p.pid,start_ticks=start_ticks(p.pid));write(directory/'worker_identity.json',identity)
                deadline=time.time()+r['motion']['duration_s']+180
                while p.poll()is None:
                    if stop or stopped(root.parent)or time.time()>deadline:
                        if same_process(identity):p.send_signal(signal.SIGINT)
                        try:p.wait(timeout=70)
                        except subprocess.TimeoutExpired:
                            emergency_cleanup(directory)
                            if same_process(identity):p.kill()
                        break
                    time.sleep(1)
            emergency_cleanup(directory);result=read(directory/'result.json');quality=dict(run_id=r['run_id'],attempt=attempt,finished=False,raw_ok=bool(result.get('sensor_integrity_ok')and result.get('motion_execution_ok')),valid_events=0)
            if quality['raw_ok']:
                try:
                    extracted=extract(directory,root_events,version)
                    events.extend(e for e in extracted if e['id']not in {x['id']for x in events});quality.update(valid_events=len(extracted),finished=True,status=result.get('status'));success=True
                except Exception:quality['extract_error']=traceback.format_exc()
            write(root/'events.json',events)
            try:mirror(root,directory)
            except Exception as error:quality['mirror_error']=str(error)
            write(directory/'overnight_result.json',quality)
            if success:break
            if stop or stopped(root.parent):break
        quality['finished']=True;records.append(quality);write(root/'collection_records.json',records)
        print(json.dumps(quality,ensure_ascii=False),flush=True)
    write(root/'collection_progress.json',dict(phase='stopped'if stop or stopped(root.parent)else'planned_300_complete',valid_events=len(events),attempted=len(records)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
