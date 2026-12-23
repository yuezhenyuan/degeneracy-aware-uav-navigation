"""Actual completed trials only; development and independent review kept separate."""
from pathlib import Path
import collections,json,time,shutil
import numpy as np
from recovery_overnight.common import read,write,csvwrite

def generate(root,tasks,cohorts,samples):
    root=Path(root);complete=[t for t in tasks if t['status']=='complete'];flat=[];per=[];groups={}
    for t in tasks:
        r=t.get('result',{});flat.append(dict(dict(id=t['id'],cohort=t['cohort'],method=t['method'],name=t['name'],role=t['role'],seed=t['config']['seed'],status=t['status'],config=json.dumps(t['config'])),**{k:v for k,v in r.items()if not isinstance(v,dict)}))
        if t['status']=='complete':
            for row in read(Path(t['output'])/'per_trajectory.json',[]):per.append(dict(trial=t['id'],cohort=t['cohort'],role=t['role'],seed=t['config']['seed'],**row))
            if t['role']=='review':groups.setdefault((t['cohort'],t['method']),[]).append(t)
    sums=[]
    keys=['recovery_rmse','trigger_rmse','full_rmse','endpoint','velocity_rmse','worst_trajectory','worse_count','overcorrection_ratio','improvement_over_physics_percent','inference_ms','throughput_examples_per_s']
    for (cohort,method),ts in groups.items():
        r=dict(cohort=cohort,method=method,seeds=len(ts))
        for k in keys:
            values=[t['result'][k]for t in ts if t['result'].get(k)is not None];r[k+'_mean']=float(np.mean(values))if values else None;r[k+'_std']=float(np.std(values))if values else None
        r['scenes']={scene:{key:float(np.mean([t['result']['scenes'][scene][key]for t in ts if scene in t['result']['scenes']]))for key in ('recovery_rmse','full_rmse','endpoint')}for scene in {s for t in ts for s in t['result']['scenes']}}
        sums.append(r)
    # Deterministic physical baseline uses exactly each cohort's independent validation trajectories.
    from .cache import load
    from .evaluation import measure,physical,summary
    for cohort in cohorts:
        events=[e for e in load(cohort['path'])if e['meta']['split']=='validation'];rs=[measure(e,{20:physical(e,20)},'B0')for e in events];base=summary(rs)
        row=dict(cohort=cohort['id'],method='B0',seeds=0,deterministic=True,scenes=base['scenes'])
        for key in keys:row[key+'_mean']=base.get(key);row[key+'_std']=0. if base.get(key)is not None else None
        sums.append(row)
        for r in rs:per.append(dict(trial=cohort['id']+'_B0_analytic',cohort=cohort['id'],role='review',seed=None,**r))
    csvwrite(root/'all_trials.csv',flat);csvwrite(root/'ablation_results.csv',[r for r in flat if '_no_'in r['name']]);csvwrite(root/'per_trajectory_results.csv',per);csvwrite(root/'review_summary.csv',[{k:v for k,v in r.items()if k!='scenes'}for r in sums]);write(root/'method_summary.json',sums)
    latest=max(cohorts,key=lambda c:c['count'])if cohorts else None;winner=None
    if latest:
        eligible=[t for t in complete if t['cohort']==latest['id']and t['role']=='development'and t['method']in ('B4','B5','B6','B7')and 'no_'not in t['name']]
        if eligible:
            winner=min(eligible,key=lambda t:t['result']['recovery_rmse']+.03*t['result']['worst_trajectory']);reviews=[t for t in complete if t['cohort']==latest['id']and t['role']=='review'and t['method']==winner['method']and t['config']['seed']==7 and t['config']==winner['config']]
            export=reviews[0]if reviews else winner;shutil.copy2(Path(export['output'])/'best.pt',root/'best_model.pt');write(root/'best_config.yaml',export['config']);write(root/'best_selection.json',dict(internal_development_trial=winner['id'],export_trial=export['id'],selected_without_validation_metrics=True,review_available=bool(reviews)))
    audit=read(root/'audit/legacy_usage_audit.json');recommended=read(root/'preflight/recommended.json')
    lines=['# DARD-Nav 时序误差重建实验报告','',time.strftime('自动更新 %Y-%m-%d %H:%M UTC',time.gmtime()),'',
      '## 当前实际状态','',f'完成 {len(complete)} 组，失败 {sum(t["status"]=="failed"for t in tasks)} 组；旧 legacy 搜索已经停止。原始数据、旧模型、旧实验均保留。',
      '这是离线实验；没有修改在线飞控、FAST-LIO核心、原扩散模型或EGO，也未接入真实无人机。原始测试20条封存。',
      '### 数据实际使用','',f'开始时新增 {audit.get("new_events")} 条，划分 {audit.get("new_splits")}。旧任务只有四批20/5、60/14、100/24、140/34（训练/验证）；其余未纳入，详见audit/legacy_usage_audit.json。',
      '|本轮批次|定位器版本|总轨迹|训练子集|内部开发|独立验证|阶段|','|---|---|---:|---:|---:|---:|---|']
    for c in cohorts:lines.append('|%s|%s|%d|%d|%d|%d|%s|'%(c['id'],c['version'],c['count'],c['split_counts']['train'],c['split_counts']['development'],c['split_counts']['validation'],c['phase']))
    lines+=['','同一完整轨迹的10/15/20帧前缀只在同一集合。归一化仅训练；内部开发选超参数与epoch，独立验证只按冻结配置/epoch复核。不同定位器队列不混合。新增轨迹提取一次后缓存，训练轮次不解析bag或CSV。',
      '## 不训练的误差下限诊断','', '各快照 physical_diagnostic.json 和CSV包含A0–A6及20帧最优常量校正的弱轴/任意三维下限。A1与A4相同，因为已有解析基线本来就是固定20帧。分阶段采用累计估计替换，不叠加。Oracle用真值只作上限分析，不进入网络或触发。恢复RMSE包含等待；另报触发后误差及等待MSE贡献。',
      '## 物理定义','',r'在固定世界弱轴 $u$，以历史窗口首帧后验为起点，定义 $q_i=[(p_i^{gt}-p_{i-1}^{gt})-(p_i^- -p_{i-1}^+)]^Tu/\Delta t_i$。它是传播区间平均速度残差（m/s），不是单时刻后验速度残差；稀疏历史区间累加内部各扫描传播。',
      r'预测修正 $c_k=\hat c_0+\sum_{hist}\hat q_i\Delta t_i+\sum_{recovery}\hat q_i\Delta t_i-C_{p,hist}-C_{p,recovery}$。$c_0$为窗口初始位置误差的学习估计，标签为$-(p_s^+-p_s^{gt})^Tu$。因此既有定位位置更新、恢复位置更新不重复计入。首间隔dt=0不参与速度损失。',
      r'恢复一致性 $q_i^{post}-q_i^{pre}+\Delta v_i=0$ 来自同一扫描共享真值速度的代数恒等式。网络分别估计两个瞬时速度残差，$\Delta v_i=v_i^+-v_i^-$只是观测修正，绝未当作真实速度误差。',
      '历史最长60秒；超过窗口的漂移只能由初始误差头估计，存在不可观测性限制。本文区间平均定义保证离线位置积分可闭合；不得把它与瞬时速度重建RMSE混为一谈。',
      '## 网络与损失','', 'B0解析（诊断A1）；B1物理+MLP；B2物理+GRU；B3原Cross-Attention；B4时序GRU；B5时序Transformer；B6加恢复一致性/平滑约束；B7相同模型按10/15/20帧分阶段替换。另独立关闭交叉注意力、速度监督、恢复一致性、积分位置损失。',
      '历史Transformer Encoder后，恢复Query交叉关联历史，再由历史token关联恢复证据重建序列。输出历史及恢复区间平均速度、恢复瞬时pre/post残差和初始位置修正。默认d=64、4头、2层、FFN=2d；搜索64/128、4/8头、2/4层、FFN2/4、dropout0.1–0.3。原B3保留32维旧架构。',
      'Huber按训练速度/位置标准差归一化；内部开发搜索速度权重0.1/0.3/1及积分权重0.3/1/3/10，额外每时序分支最多3次开发集损失配比诊断，不再次据此复核同批独立验证。默认权重：速度1、积分位置1、恢复一致性0.1、加速度尺度0.1m/s²的平滑0.001；初始位置监督0.1独立保留。各项可关闭，实际权重及尺度在每组config/normalization中。',
      '## 独立验证结果（只列真正完成的组）','', '|批次/算法|种子数|恢复RMSE均值±标准差/m|整段RMSE/m|终点/m|相对物理改善/%|退步轨迹数均值|','|---|---:|---:|---:|---:|---:|---:|']
    for r in sums:lines.append('|%s/%s|%d|%.4f ± %.4f|%.4f|%.4f|%.1f|%.1f|'%(r['cohort'],r['method'],r['seeds'],r['recovery_rmse_mean'],r['recovery_rmse_std'],r['full_rmse_mean'],r['endpoint_mean'],r['improvement_over_physics_percent_mean'],r['worse_count_mean']))
    if not sums:lines.append('独立复核尚未完成；页面排行榜此时仅为内部开发指标，不能称作新测试结果。')
    lines+=['','## 资源与限制','',f'实测推荐 {recommended}。2/4/8并发均测过；在最高吞吐5%内选更少并发。运行时检测他人GPU进程、磁盘余量和显存，不通过堆大网络填满显存。',
      '旧程序没有保留连续GPU历史，无法补造过去平均利用率。本轮每60秒保存resource_history.csv的GPU、显存、CPU/iowait与每小时有效实验数；每组记录缓存后吞吐和包含积分的模型前向耗时；不包括在线特征提取与ROS通信。速度重建RMSE按10/15/20前缀合并统计。',
      '内部开发连续多组无收益后停止该分支；每批最多6轮搜索，每方法至多20个配置，总任务270，最多12小时。失败最多重试一次，OOM减batch。日志保留失败、不覆盖任何旧权重。',
      '是否有效必须看全部独立验证、退步数和多种子，不只挑选最优轨迹。纯离线整段误差计算只在触发后加偏移，不是事后重写退化期间整条历史轨迹，也不等于闭环导航收益。',
      '', '![对照](method_comparison.png)','![曲线](training_curves.png)','![误差下限](physical_floor.png)','![GPU](gpu_utilization.png)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');shutil.copy2(root/'REPORT.md',root/'OVERNIGHT_REPORT.md')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,4));show=sums[-14:]
    if show:ax.bar(range(len(show)),[r['recovery_rmse_mean']for r in show],yerr=[r['recovery_rmse_std']for r in show]);ax.set_xticks(range(len(show)),[r['method']for r in show],rotation=30)
    else:ax.text(.5,.5,'Independent review pending',transform=ax.transAxes,ha='center')
    ax.set_ylabel('Recovery RMSE (m)');fig.tight_layout();fig.savefig(root/'method_comparison.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    if winner:
        h=read(Path(winner['output'])/'training.json',[]);axs[0].plot([r['epoch']for r in h],[r['loss']for r in h]);axs[1].plot([r['epoch']for r in h],[r['development_score']for r in h])
    axs[0].set_ylabel('Training loss');axs[1].set_ylabel('Development objective');fig.tight_layout();fig.savefig(root/'training_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    if latest:
        d=read(Path(latest['path'])/'physical_diagnostic.json').get('methods',{});names=['A0','A1','A2','A3','A4','A5','A6','ORACLE20_WEAK','ORACLE20_3D'];ax.bar(names,[d[n]['recovery_rmse']for n in names]);ax.tick_params(axis='x',rotation=30)
    ax.set_ylabel('Recovery RMSE (m)');fig.tight_layout();fig.savefig(root/'physical_floor.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    if samples:ax.plot([(s['time']-samples[0]['time'])/3600 for s in samples],[s['gpu_util']for s in samples]);ax.set_ylim(0,100)
    ax.set_xlabel('Elapsed hours');ax.set_ylabel('GPU utilization (%)');fig.tight_layout();fig.savefig(root/'gpu_utilization.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    import argparse,traceback
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args();root=Path(args.root)
    try:
        generate(root,read(root/'tasks.json',[]),read(root/'cohorts.json',[]),read(root/'resource_history.json',[]))
        write(root/'report_status.json',dict(success=True,updated=time.time()))
    except Exception:
        write(root/'report_status.json',dict(success=False,updated=time.time(),error=traceback.format_exc()));raise
