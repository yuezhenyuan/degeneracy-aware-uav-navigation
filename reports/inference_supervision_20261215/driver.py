"""Independent, validation-only A/B controller with a precommitted seed gate."""
import os,sys,json,time,subprocess,signal,hashlib,csv,traceback
from pathlib import Path
import numpy as np
CODE=Path('/home/yunqi/DARD-Nav/inference_supervision_20261215_001')
ROOT=Path('/home/yunqi/DARD-Nav/training_runs/inference_supervision_20261215_001')
A7=Path('/home/yunqi/DARD-Nav/training_runs/displacement_ablation_20261215_001/displacement')
FIRST=Path('/home/yunqi/DARD-Nav/training_runs/formal_001_20261214/best_position.pt')
SPLIT=Path('/home/yunqi/DARD-Nav/data_preparation_20261214_001/fixed_split.json')
PY='/home/yunqi/DARD-Nav/data_preparation_20261214_001/.venv/bin/python'
sys.path.insert(0,str(CODE/'source'))
from learning_compensation.evaluation.inference_direction import direction_metrics

def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def status(stage,**kw):
 d=dict(stage=stage,time=time.time(),**kw);write(ROOT/'orchestration.json',d);print(json.dumps(d,ensure_ascii=False),flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
 except FileNotFoundError:return False

def wait_run(path,pid):
 while True:
  f=path/'progress.json'
  if f.exists():
   d=read(f)
   if d['stage']=='complete' and (path/'final_summary.json').exists():return
  if not alive(pid):raise RuntimeError(f'Worker {pid} stopped without complete run: {path}')
  time.sleep(10)

def GPUs():
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 return [r.split(', ')for r in rows if float(r.split(', ')[2])<1024 and float(r.split(', ')[3])<5 and r.split(', ')[1]not in apps]

def pair(seed):
 while True:
  available=GPUs()
  if len(available)>=2:break
  status('waiting_for_two_idle_gpus',seed=seed);time.sleep(15)
 jobs=[]
 for method,gpu in zip(['A','B'],available[:2]):
  name=f'{method}_seed{seed}';out=ROOT/name
  if out.exists():raise FileExistsError(str(out))
  c=read(CODE/'source/learning_compensation/configs/inference_supervision_round1.json')
  c.update(seed=seed,inference_supervision_weight=1. if method=='B'else 0.)
  cfg=ROOT/'configs'/(name+'.json');write(cfg,c)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu[1],DARD_GPU_UUID=gpu[1],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',MPLBACKEND='Agg')
  with (ROOT/'logs'/(name+'.log')).open('ab',buffering=0)as log:
   p=subprocess.Popen([PY,'-u','-m','learning_compensation.training.formal','--split',str(SPLIT),'--config',str(cfg),'--output',str(out)],cwd=CODE/'source',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=lambda:signal.signal(signal.SIGHUP,signal.SIG_IGN),close_fds=True)
  jobs.append(dict(method=method,pid=p.pid,gpu=gpu,output=str(out)))
 write(ROOT/f'launch_seed{seed}.json',jobs);status('paired_training',seed=seed,jobs=jobs)
 for job in jobs:wait_run(Path(job['output']),job['pid'])
 return ROOT/f'A_seed{seed}',ROOT/f'B_seed{seed}'

def summarize(seed,a,b):
 entries=read(SPLIT)['splits']['validation']
 ar=read(a/'validation_best_position/metrics.json');br=read(b/'validation_best_position/metrics.json')
 if [r['trajectory_id']for r in ar['trajectories']]!=[r['trajectory_id']for r in br['trajectories']]:raise ValueError('Different validation trajectories')
 if (a/'normalization.json').read_bytes()!=(b/'normalization.json').read_bytes():raise ValueError('Normalization changed')
 da=direction_metrics(a,entries);db=direction_metrics(b,entries)
 if da['target_active']!=db['target_active']:raise ValueError('Direction target denominator changed')
 rows=[]
 for i,(ra,rb)in enumerate(zip(ar['trajectories'],br['trajectories'])):
  if ra['samples']!=rb['samples'] or ra['start_s']!=rb['start_s'] or ra['end_s']!=rb['end_s']:raise ValueError('Evaluation interval changed')
  row=dict(trajectory=ra['trajectory_id'],uncompensated_rmse_m=ra['metrics']['baseline']['position_rmse_3d_m'])
  for label,r,dr in [('A',ra,da['trajectories'][i]),('B',rb,db['trajectories'][i])]:
   m=r['metrics']['weak'];row.update({label+'_position_rmse_m':m['position_rmse_3d_m'],label+'_velocity_rmse_mps':m['velocity_rmse_3d_mps'],label+'_endpoint_error_m':m['endpoint_error_3d_m'],label+'_wrong_direction_frames':dr['wrong'],label+'_direction_target_frames':dr['target_active']})
  rows.append(row)
 out=ROOT/f'comparison_seed{seed}';out.mkdir(exist_ok=False)
 with (out/'all20.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(seed=seed,A=ar['metrics']['weak'],B=br['metrics']['weak'],uncompensated=ar['metrics']['baseline'],
  A_epoch=ar['selected_epoch'],B_epoch=br['selected_epoch'],A_direction=da,B_direction=db,
  A_worsened=sum(r['A_position_rmse_m']>r['uncompensated_rmse_m']+1e-8 for r in rows),
  B_worsened=sum(r['B_position_rmse_m']>r['uncompensated_rmse_m']+1e-8 for r in rows),
  improved_vs_A=[r['trajectory']for r in rows if r['B_position_rmse_m']<r['A_position_rmse_m']-1e-8],
  regressed_vs_A=[r['trajectory']for r in rows if r['B_position_rmse_m']>r['A_position_rmse_m']+1e-8],
  position_improvement_fraction=1-br['metrics']['weak']['position_rmse_3d_m']/ar['metrics']['weak']['position_rmse_3d_m'],test_evaluated=False)
 write(out/'summary.json',result)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(12,4),constrained_layout=True);x=np.arange(20)
 ax.bar(x-.18,[r['A_position_rmse_m']for r in rows],.36,label='A: x0 + displacement');ax.bar(x+.18,[r['B_position_rmse_m']for r in rows],.36,label='B: + deployed velocity')
 ax.set_xticks(x,[r['trajectory'].replace('_validation_','-')for r in rows],rotation=60,ha='right',fontsize=8);ax.set_ylabel('3D position RMSE / m');ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(out/'all20.png',dpi=150);plt.close(fig)
 for name in ['mixed_validation_001','mixed_validation_004','mixed_validation_006']:
  i=next(i for i,r in enumerate(ar['trajectories'])if r['trajectory_id']==name)
  p=Path(entries[i]['path']);x=np.load(p.parent/'x.npy',mmap_mode='r');gains,basis,valid=__import__('learning_compensation.runtime.direction',fromlist=['geometry']).geometry(np.asarray(x[:,-1,:]));weak=(basis*((1-gains)*valid[:,None])[:,None,:])@basis.transpose(0,2,1)
  with np.load(p)as z:desired=np.einsum('nij,njk,nk->ni',z['rotation'],weak,z['y'])
  fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
  for label,run,color in [('A',a,'tab:red'),('B',b,'tab:blue')]:
   with np.load(run/'validation_best_position'/f'{i:02d}.npz')as z:
    t=z['t']-z['t'][0];axis=z['truth_position'][-1]-z['truth_position'][0];axis/=np.linalg.norm(axis)
    axs[0].plot(t,z['weak_residual_world']@axis*100,label=label,color=color)
    axs[1].plot(t,(z['weak_position']-z['baseline_position'])@axis,label=label,color=color)
    axs[2].plot(t,np.linalg.norm(z['weak_position']-z['truth_position'],axis=1),label=label,color=color)
    if label=='A':
     axs[0].plot(t,desired@axis*100,label='target (weak-projected)',color='green');axs[1].plot(t,(z['truth_position']-z['baseline_position'])@axis,label='position needed',color='green');axs[2].plot(t,np.linalg.norm(z['baseline_position']-z['truth_position'],axis=1),label='uncompensated',color='gray')
  for ax,title in zip(axs,['Axial correction / cm/s','Integrated correction / m','3D position error / m']):ax.set_ylabel(title);ax.legend(fontsize=8);ax.grid(alpha=.2)
  axs[0].set_title(name);axs[-1].set_xlabel('Time from first valid window / s');fig.savefig(out/(name+'.png'),dpi=150);plt.close(fig)
 return result

def main():
 import fcntl
 lock=(ROOT/'driver.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protected={str(p):sha(p)for p in [FIRST,A7/'best_position.pt',A7/'last.pt']};write(ROOT/'protected_baselines.json',protected)
 launches=read(ROOT/'initial_launch.json');status('waiting_for_A_equivalence')
 sanity=ROOT/'A_seed7_equivalence'
 while not (sanity/'last.pt').exists():
  if not alive(launches['A_seed7_equivalence']['pid']):raise RuntimeError('A equivalence failed')
  time.sleep(5)
 first=read(sanity/'validation_epochs/epoch_001.json');old=read(A7/'validation_epochs/epoch_001.json')
 # The objective and model selection inputs must be bit-for-bit equivalent.
 equivalence=first['metrics']==old['metrics'];write(ROOT/'A_equivalence.json',dict(exact_validation_metrics=equivalence))
 if not equivalence:raise RuntimeError('A disabled path does not reproduce the archived control')
 status('training_seed7',job=launches['B_seed7']);wait_run(ROOT/'B_seed7',launches['B_seed7']['pid'])
 r=summarize(7,A7,ROOT/'B_seed7');gate=read(ROOT/'precommitted_gate.json')
 checks=dict(position=r['position_improvement_fraction']>=gate['min_position_improvement_fraction'],
  velocity=r['B']['velocity_rmse_3d_mps']<=r['A']['velocity_rmse_3d_mps'],endpoint=r['B']['endpoint_error_mean_m']<=r['A']['endpoint_error_mean_m'],
  worsened_count=r['B_worsened']<=r['A_worsened'],direction=r['B_direction']['wrong_percent_of_common_target_frames']<=r['A_direction']['wrong_percent_of_common_target_frames'])
 passed=all(checks.values());write(ROOT/'seed7_gate_result.json',dict(passed=passed,checks=checks));results=[r]
 if passed:
  for seed in gate['additional_seeds']:
   a,b=pair(seed);results.append(summarize(seed,a,b))
 for name,expected in protected.items():
  if sha(name)!=expected:raise RuntimeError('Protected baseline changed')
 summary=dict(complete=True,gate_passed=passed,seeds=[r['seed']for r in results],test_evaluated=False,baseline_hashes_unchanged=True,
  per_seed=[dict(seed=r['seed'],A_position=r['A']['position_rmse_3d_m'],B_position=r['B']['position_rmse_3d_m'],improvement_percent=100*r['position_improvement_fraction'],A_worsened=r['A_worsened'],B_worsened=r['B_worsened'])for r in results])
 write(ROOT/'experiment_complete.json',summary)
 lines=['# 部署输出监督 A/B 对照报告','','A：x0重建＋短窗位移损失。B：在A上增加部署一致的速度残差监督，权重1。原网络、划分、训练集归一化、10步DDIM和推理种子17不变。',
  '',f'首种子收益门槛是否通过：{passed}。门槛在训练前固定：位置RMSE至少改善5%，速度及末端误差不变差、相对未补偿变差条数不增加、共同目标帧上的方向错误率不增加。未通过则停止扩大。',
  '', '新增损失：反归一化后，预测与标签都用同一在线弱方向矩阵限制；三维平方误差均值除以训练标签三个方差的平均值。其输入仅为历史条件和原predict内部固定纯高斯噪声，标签只参与最终损失。每轮全部66,543个打乱训练窗口都接受该监督，避免被4个连续片段主导。',
  '', '| 种子 | A位置RMSE/m | B位置RMSE/m | 改善 | A变差轨迹 | B变差轨迹 |','|---|---:|---:|---:|---:|---:|']
 for r in results:lines.append(f'| {r["seed"]} | {r["A"]["position_rmse_3d_m"]:.4f} | {r["B"]["position_rmse_3d_m"]:.4f} | {100*r["position_improvement_fraction"]:.1f}% | {r["A_worsened"]} | {r["B_worsened"]} |')
 for r in results:
  seed=r['seed'];lines+=['',f'## 种子{seed}完整验证指标（最优轮：A={r["A_epoch"]}，B={r["B_epoch"]}）','','| 指标 | A | B |','|---|---:|---:|']
  for label,key in [('位置RMSE/m','position_rmse_3d_m'),('弱方向位置RMSE/m','position_rmse_weak_m'),('速度RMSE/m/s','velocity_rmse_3d_mps'),('平均末端误差/m','endpoint_error_mean_m')]:lines.append(f'| {label} | {r["A"][key]:.5f} | {r["B"][key]:.5f} |')
  lines += [f'| 方向错误/共同目标帧 % | {r["A_direction"]["wrong_percent_of_common_target_frames"]:.2f} | {r["B_direction"]["wrong_percent_of_common_target_frames"]:.2f} |',f'| 输出幅度≤0.1cm/s的目标帧 % | {r["A_direction"]["abstain_percent"]:.2f} | {r["B_direction"]["abstain_percent"]:.2f} |','', '改善轨迹：'+', '.join(r['improved_vs_A']), '','退步轨迹：'+', '.join(r['regressed_vs_A']),'',f'[全部20条CSV](comparison_seed{seed}/all20.csv)', '',f'![全部20条](comparison_seed{seed}/all20.png)']
 lines+=['','方向指标：真实弱方向速度残差长度>0.1cm/s为共同目标帧；预测也>0.1cm/s且与目标点积<0记为方向错误。同时报告近零输出，避免通过不输出掩盖方向问题。','', '假设核验见独立preflight诊断。低噪声标签含答案属于扩散训练机制，本次有限诊断不能将其视为唯一原因；完整解释需结合训练/验证差距和打乱条件对照。', '', '所有结果为验证集离线叠加补偿，非滤波器内部更新或闭环导航效果。两个额外种子仅作稳定性检查，不是严格统计显著性证明。']
 (ROOT/'对照报告.md').write_text('\n'.join(lines)+'\n');status('complete',summary=summary)

if __name__=='__main__':
 try:main()
 except Exception as e:
  status('failed',error=str(e));(ROOT/'driver_failure.txt').write_text(traceback.format_exc());raise
