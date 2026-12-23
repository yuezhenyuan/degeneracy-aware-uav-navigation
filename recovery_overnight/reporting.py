"""All trials retained. Only completed actual runs enter performance tables."""
import collections,json,shutil,time
from pathlib import Path
import numpy as np
from .common import read,write,csvwrite

def generate(root,trials,state):
    root=Path(root);review=[r for r in trials if r['role']=='review'and r['status']=='complete'];per=[];groups={}
    for r in review:
        group=r['cohort']+'/'+r['method'];groups.setdefault(group,[]).append(r)
        for row in read(Path(r['directory'])/'per_trajectory.json',[]):per.append(dict(trial=r['id'],cohort=r['cohort'],method=r['method'],seed=r['config']['seed'],**row))
    summaries=[]
    for group,runs in groups.items():
        row=dict(group=group,cohort=runs[0]['cohort'],method=runs[0]['method'],seeds=len(runs))
        for k in ('recovery_rmse','trigger_rmse','full_rmse','endpoint','worse_count','worst_recovery_rmse','overshoot','overshoot_m','parameters','inference_ms'):
            values=[r['metrics'][k]for r in runs];row[k+'_mean']=float(np.mean(values));row[k+'_std']=float(np.std(values))
        values=[r['metrics']['direction_accuracy']for r in runs if r['metrics']['direction_accuracy']is not None];row['direction_accuracy_mean']=float(np.mean(values))if values else None;summaries.append(row)
    csvwrite(root/'per_trajectory_results.csv',per);csvwrite(root/'robustness_results.csv',summaries)
    write(root/'method_summary.json',summaries)
    # Pareto fronts are built within each numerical estimator cohort, never across versions.
    fronts=[]
    for cohort in {r['cohort']for r in trials}:
        rows=[r for r in trials if r['cohort']==cohort and r['status']=='complete'and r['role']!='review']
        for r in rows:
            a=r['metrics'];dominated=any(all(q['metrics'][k]<=a[k]for k in ('recovery_rmse','worst_recovery_rmse','worse_count'))and any(q['metrics'][k]<a[k]for k in ('recovery_rmse','worst_recovery_rmse','worse_count'))for q in rows)
            if not dominated:fronts.append(dict(id=r['id'],cohort=cohort,method=r['method'],**a))
    csvwrite(root/'pareto_results.csv',fronts)
    lines=['# DARD-Nav 4.4 通宵实验报告','',time.strftime('本报告自动生成：%Y-%m-%d %H:%M:%S UTC',time.gmtime()),'',
        '## 状态与边界','',f"已完成{sum(r['status']=='complete'for r in trials)}组，失败{sum(r['status']=='failed'for r in trials)}组。失败日志和所有轨迹保留。搜索方案为：{read(root/'protocol.json').get('search','unknown')}。",
        '按最新指令持续运行至用户停止；北京时间2026-12-21 08:00为阶段报告节点，不自动关机。07:30起执行阶段统一复核，之后继续运行。',
        'FAST-LIO核心、EGO、扩散模型均未修改。测试20条始终封存，真值只参与标签、开发集指标与独立复核。',
        '原40条训练按完整轨迹/运动组固定内部开发划分；原10条验证只用于预先定义的有限统一复核批次，不参与搜索或最佳权重选择。新增数据与旧版本分开建模，按定位器指纹建立独立队列。',
        '', '## 方法','',
        'E0原始交叉注意力；E1仅正负均衡；E2仅方向损失；E3仅残差幅度加权Huber；E4方向/幅度双头；E5仅MC-dropout在线置信门控；E6组合内部开发集有效改进。近零死区0.03m，方向损失连续降权；归一化仅拟合每次训练子集。',
        '保留解析c_phy=0.5*T*Δv−Cp和恢复20帧触发。符号规范化同时作用于弱轴、投影速度/位置修正、物理修正和标签，方向翻转测试要求世界系输出不变。',
        'MLP、GRU、去交叉注意力、无物理先验Transformer使用同一数据/触发规则和相近候选预算。纯Transformer去除输入中的解析c_phy并学习完整当前修正量，避免伪装成无先验。',
        '训练最多200轮，开发集early stopping、ReduceLROnPlateau、clip=1。随机搜索时25轮后允许按开发集阈值逐步淘汰；OOM降batch、最多重试一次。所有被淘汰、异常和失败轨迹保留。',
        '多种子固定7、17、42、100、2026。先按内部开发集多种子均值、波动与最坏轨迹选候选，再按预定epoch在完整训练集重训；独立复核不参与该次权重选择。导出种子7的内部开发胜出模型，不选复核集最优种子。',
        '', '## 原冻结基线（历史成绩，非本轮新测试）','',
        '|方法|恢复RMSE/m|','|---|---:|','|不校正|2.2888|','|物理|0.8980|','|物理+MLP|0.7347|','|物理+原Transformer|0.7217|','',
        '## 本轮统一复核（只列实际完成结果）','',
        '|数据队列/方法|完成种子数|恢复RMSE均值±标准差|整段RMSE|终点误差|退步轨迹数均值|最坏恢复RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:lines.append('|%s|%d|%.4f ± %.4f|%.4f|%.4f|%.1f|%.4f|'%(r['group'],r['seeds'],r['recovery_rmse_mean'],r['recovery_rmse_std'],r['full_rmse_mean'],r['endpoint_mean'],r['worse_count_mean'],r['worst_recovery_rmse_mean']))
    if not summaries:lines.append('尚未完成独立统一复核；此时进度页面上的最优指标仅为内部开发集成绩，不得称为原验证集或独立测试成绩。')
    lines+=['','## 有效与无效改进','']
    for p in root.glob('effective_*.json'):lines.append(p.stem+'：'+json.dumps(read(p),ensure_ascii=False))
    lines+=['','## 导出与局限','', '当前导出模型：'+json.dumps(state.get('exported_model',{}),ensure_ascii=False),
        '训练损失与开发集曲线均保存，可检查训练下降而开发误差反弹。所有逐轨迹成绩含Mixed/Turn Mixed分类和方向错误，不能只展示改善项。',
        '仅凭单次最优或内部开发集结果不能证明泛化，也不能保证全局最优。验证复核存在既往研究使用历史，不能冒称全新测试集。',
        '在线闭环需要先通过离线多种子、弱轴翻转和接口门槛；目前导航状态见navigation_status.json。未实际运行导航时，不报告导航成功率。',
        '计时为单事件预处理/归一化及网络推理（置信门控含8次采样），并非只计CUDA算子；对比采用统一口径。',
        '完整记录见all_trials.csv、ablation_results.csv、per_trajectory_results.csv、pareto_results.csv及各trial目录。',
        '', '![方法比较](method_comparison.png)','![稳定性](robustness_comparison.png)','![训练曲线](training_curves.png)','![方向](residual_direction.png)']
    (root/'OVERNIGHT_REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    # Report plotting is bounded even while the perpetual search grows.
    choices=summaries[-12:]
    fig,ax=plt.subplots(figsize=(12,4))
    if choices:
        ax.bar(np.arange(len(choices)),[r['recovery_rmse_mean']for r in choices],yerr=[r['recovery_rmse_std']for r in choices],color='#4676b8');ax.set_xticks(np.arange(len(choices)));ax.set_xticklabels([r['method']for r in choices],rotation=30,ha='right')
    else:ax.text(.5,.5,'Independent review pending',ha='center',transform=ax.transAxes)
    ax.set_ylabel('Recovery RMSE (m)');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'method_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4))
    for r in choices:
        rows=[x for x in review if x['cohort']==r['cohort']and x['method']==r['method']];ax.plot([x['config']['seed']for x in rows],[x['metrics']['recovery_rmse']for x in rows],marker='o',label=r['method'])
    ax.set_xlabel('Seed');ax.set_ylabel('Recovery RMSE (m)');ax.grid(alpha=.2)
    if choices:ax.legend(fontsize=8,ncol=3)
    fig.tight_layout();fig.savefig(root/'robustness_comparison.png',dpi=150);plt.close(fig)
    chosen=None
    for r in reversed(review):
        if r['method']=='E_selected_1':chosen=r;break
    if chosen is None:chosen=next((r for r in reversed(trials)if r['status']=='complete'),None)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    if chosen:
        log=read(Path(chosen['directory'])/'training.json',[]);axs[0].plot([r['epoch']for r in log],[r['training_loss']for r in log]);axs[1].plot([r['epoch']for r in log],[r['development_recovery_rmse']if r['development_recovery_rmse']is not None else np.nan for r in log])
    axs[0].set_ylabel('Training loss');axs[1].set_ylabel('Internal-development recovery RMSE');fig.tight_layout();fig.savefig(root/'training_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4))
    if chosen:
        rows=read(Path(chosen['directory'])/'per_trajectory.json',[]);x=np.arange(len(rows));ax.bar(x-.18,[r['label']for r in rows],.36,label='Required residual');ax.bar(x+.18,[r['network_residual']or 0. for r in rows],.36,label='Prediction');ax.axhline(0,color='black',lw=.8);ax.legend()
    ax.set_ylabel('Signed weak-axis residual (m)');fig.tight_layout();fig.savefig(root/'residual_direction.png',dpi=150);plt.close(fig)
