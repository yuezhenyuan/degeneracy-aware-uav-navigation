"""Compare two completed validation runs; never opens the test split."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def compare(baseline, experiment):
    baseline,experiment=Path(baseline),Path(experiment)
    a=json.loads((baseline/'validation_best_position/metrics.json').read_text())
    run=experiment/'displacement'
    b=json.loads((run/'validation_best_position/metrics.json').read_text())
    ar={r['trajectory_id']:r for r in a['trajectories']};br={r['trajectory_id']:r for r in b['trajectories']}
    if set(ar)!=set(br) or len(ar)!=20:raise ValueError('Must compare all same 20 validation trajectories')
    rows=[]
    for name,r in ar.items():
        other=br[name]
        if r['samples']!=other['samples'] or r['start_s']!=other['start_s'] or r['end_s']!=other['end_s']:
            raise ValueError('Evaluation interval mismatch')
        for key in ('position_sse','velocity_sse'):
            if not np.isclose(r['metrics']['baseline'][key],other['metrics']['baseline'][key],rtol=1e-12):
                raise ValueError('Uncompensated input changed')
        original=r['metrics']['baseline']['position_rmse_3d_m'];av=r['metrics']['weak']['position_rmse_3d_m'];bv=other['metrics']['weak']['position_rmse_3d_m']
        rows.append(dict(trajectory=name,uncompensated_position_rmse_m=original,
            original_loss_position_rmse_m=av,displacement_loss_position_rmse_m=bv,
            difference_vs_original_loss_m=bv-av,
            worsened_vs_uncompensated=bv>original+1e-8))
    out=experiment/'comparison';out.mkdir(exist_ok=False)
    with (out/'all_20_trajectories.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=dict(uncompensated=a['metrics']['baseline'],original_loss=a['metrics']['weak'],
        displacement_loss=b['metrics']['weak'],baseline_epoch=a['selected_epoch'],new_epoch=b['selected_epoch'],
        worsened_original=sum(r['original_loss_position_rmse_m']>r['uncompensated_position_rmse_m']+1e-8 for r in rows),
        worsened_displacement=sum(r['worsened_vs_uncompensated'] for r in rows),
        better_than_original_loss=sum(r['difference_vs_original_loss_m']< -1e-8 for r in rows),
        test_evaluated=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    signed=[]
    for name in ['mixed_validation_001','mixed_validation_004','mixed_validation_006']:
        i=next(i for i,r in enumerate(a['trajectories'])if r['trajectory_id']==name)
        j=next(j for j,r in enumerate(b['trajectories'])if r['trajectory_id']==name)
        with np.load(baseline/'validation_best_position'/f'{i:02d}.npz') as za,np.load(run/'validation_best_position'/f'{j:02d}.npz') as zb:
            axis=za['truth_position'][-1]-za['truth_position'][0];axis/=np.linalg.norm(axis)
            t=za['t']-za['t'][0];target=(za['truth_velocity']-za['baseline_velocity'])@axis
            fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
            axs[0].plot(t,target*100,color='green',label='required (offline label)')
            for data,label,color in [(za,'original loss','tab:red'),(zb,'+ displacement','tab:blue')]:
                correction=data['weak_residual_world']@axis;m=data['weak_mask'];active=m&(abs(target)>.001)&(abs(correction)>.001)
                signed.append(dict(trajectory=name,method=label,mean_predicted_cmps=float(correction[m].mean()*100),
                    mean_target_cmps=float(target[m].mean()*100),mean_bias_cmps=float((correction[m]-target[m]).mean()*100),
                    wrong_sign_percent=float(np.mean(target[active]*correction[active]<0)*100) if active.any()else None,
                    endpoint_correction_m=float((data['weak_position'][-1]-data['baseline_position'][-1])@axis)))
                axs[0].plot(t,correction*100,label=label,color=color)
                axs[1].plot(t,(data['weak_position']-data['baseline_position'])@axis,label=label,color=color)
                axs[2].plot(t,np.linalg.norm(data['weak_position']-data['truth_position'],axis=1),label=label,color=color)
            axs[1].plot(t,(za['truth_position']-za['baseline_position'])@axis,color='green',label='required position correction')
            axs[2].plot(t,np.linalg.norm(za['baseline_position']-za['truth_position'],axis=1),color='gray',label='uncompensated')
            for ax,label in zip(axs,['Axial velocity correction / cm/s','Integrated axial correction / m','3D position error / m']):
                ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=8)
            axs[0].set_title(name);axs[-1].set_xlabel('Time since first valid window / s');fig.savefig(out/(name+'.png'),dpi=150);plt.close(fig)
    summaries['selected_trajectory_bias']=signed
    (out/'summary.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+'\n')
    bm=summaries['original_loss']['position_rmse_3d_m'];dm=summaries['displacement_loss']['position_rmse_3d_m']
    lines=['# 短窗位移一致性损失对照结果','','仅比较验证集20条；旧方法取第一轮第4轮权重，新方法取本次验证位置最优轮，不使用测试集。',
        '',f'整段三维位置RMSE：{bm:.4f} → {dm:.4f} m；相对变化：{(dm/bm-1)*100:+.2f}%。',
        f'相对未补偿变差轨迹：{summaries["worsened_original"]} → {summaries["worsened_displacement"]}条；新方法优于原补偿的轨迹：{summaries["better_than_original_loss"]}/20。',
        f'新方法位置最优轮：{b["selected_epoch"]}。','','| 指标 | 未补偿 | 原重建损失 | 增加位移损失 |','|---|---:|---:|---:|']
    for label,key in [('三维位置RMSE / m','position_rmse_3d_m'),('弱方向位置RMSE / m','position_rmse_weak_m'),('三维速度RMSE / m/s','velocity_rmse_3d_mps'),('平均末端误差 / m','endpoint_error_mean_m')]:
        lines.append('| '+label+' | '+' | '.join(f'{summaries[k][key]:.4f}'for k in ['uncompensated','original_loss','displacement_loss'])+' |')
    lines+=['','| 验证轨迹 | 未补偿 / m | 原补偿 / m | 新补偿 / m |','|---|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["trajectory"]} | {r["uncompensated_position_rmse_m"]:.4f} | {r["original_loss_position_rmse_m"]:.4f} | {r["displacement_loss_position_rmse_m"]:.4f} |')
    lines+=['','图中依次显示速度修正、积分位移、位置误差。需结合summary.json中的三个轨迹持续偏置与方向反号比例判断，不能只凭汇总RMSE宣称方向已修正。',
        '', '原始重建损失、网络、数据划分、推理种子及10步DDIM均保持不变。新损失在训练轨迹连续21个端点（约2秒）上，对同一在线弱方向投影后的预测和标签做世界系梯形积分，以训练集速度归一化尺度和窗口时长归一化，权重1。训练使用原可求导DDIM预测，真值仅用于标签。',
        '', '本次是单个训练种子、单个预先指定权重的离线消融，不是统计显著性或闭环效果证明。']
    for name in ['mixed_validation_001','mixed_validation_004','mixed_validation_006']:lines+=['',f'![{name}]({name}.png)']
    (out/'对照结果报告.md').write_text('\n'.join(lines)+'\n')
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--baseline',required=True);parser.add_argument('--experiment',required=True)
    args=parser.parse_args();compare(args.baseline,args.experiment)
