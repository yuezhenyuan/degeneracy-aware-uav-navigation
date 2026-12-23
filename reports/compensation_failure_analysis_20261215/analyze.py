from pathlib import Path
import numpy as np,json,csv,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).parent;SRC=ROOT.parent/'formal_round1_20261214/artifacts/validation_best_position'
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
report=json.loads((SRC/'metrics.json').read_text());assert report['selected_epoch']==4
wanted=['mixed_validation_001','mixed_validation_004','mixed_validation_006'];results=[];series=[]
rmse=lambda x:float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
for name in wanted:
 i=next(i for i,r in enumerate(report['trajectories']) if r['trajectory_id']==name);row=report['trajectories'][i]
 with np.load(SRC/f'{i:02d}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
 t=d['t']-d['t'][0];dt=np.diff(t);assert (dt>0).all()
 for v in d.values():assert np.isfinite(v).all()
 axis=d['truth_position'][-1]-d['truth_position'][0];axis/=np.linalg.norm(axis)
 target=d['truth_velocity']-d['baseline_velocity'];q=d['weak_residual_world'];raw=d['raw_residual_world'];y=target@axis;pred=q@axis;m=d['weak_mask'];c=d['weak_position']-d['baseline_position'];need=d['truth_position']-d['baseline_position'];p=need@axis;ci=c@axis
 integ=np.zeros_like(q);integ[1:]=np.cumsum(.5*(q[1:]+q[:-1])*dt[:,None],axis=0)
 active=m&(abs(y)>.001)&(abs(pred)>.001)
 same=m&(y*pred>0);wrong=m&(y*pred<0)
 # Ratio of means of absolute amplitudes; not a pointwise ratio near zero.
 b=rmse(need);w=rmse(c-need);flip=rmse(-c-need)
 cut=np.flatnonzero(m[:-1]&~m[1:])+1;exitidx=int(cut[0]);exitt=t[exitidx]
 stats=dict(trajectory=name,selected_epoch=4,axis_world=axis.tolist(),samples=len(t),dt_median_s=float(np.median(dt)),evaluated_start_absolute_s=float(d['t'][0]),duration_s=float(t[-1]),weak_end_relative_s=float(t[exitidx-1]),first_nonweak_relative_s=float(exitt),weak_frames=int(m.sum()),target_axial_mean_cmps=float(y[m].mean()*100),predicted_axial_mean_cmps=float(pred[m].mean()*100),axial_error_mean_cmps=float((pred[m]-y[m]).mean()*100),target_abs_mean_cmps=float(abs(y[m]).mean()*100),predicted_abs_mean_cmps=float(abs(pred[m]).mean()*100),amplitude_ratio=float(abs(pred[m]).mean()/abs(y[m]).mean()),wrong_sign_percent=float(np.mean(y[active]*pred[active]<0)*100),sign_comparable_frames=int(active.sum()),wrong_sign_threshold_cmps=.1,raw_axial_mean_cmps=float((raw@axis)[m].mean()*100),raw_weak_axial_difference_max_cmps=float(abs((raw-q)@axis)[m].max()*100),raw_weak_axial_difference_mean_cmps=float(abs((raw-q)@axis)[m].mean()*100),position_rmse_baseline_m=b,position_rmse_weak_m=w,position_rmse_sign_flip_diagnostic_m=flip,endpoint_needed_axial_m=float(p[-1]),endpoint_applied_axial_m=float(ci[-1]),baseline_endpoint_3d_m=float(np.linalg.norm(need[-1])),weak_endpoint_3d_m=float(np.linalg.norm(c[-1]-need[-1])),post_weak_residual_max_mps=float(np.linalg.norm(q[~m],axis=1).max()),post_exit_correction_change_m=float(np.linalg.norm(c[-1]-c[exitidx])),saved_position_integration_max_error_m=float(abs(c-integ).max()),saved_velocity_addition_max_error_mps=float(abs(d['weak_velocity']-d['baseline_velocity']-q).max()),weak_rmse_baseline_m=rmse(need[m]),weak_rmse_corrected_m=rmse((c-need)[m]),post_weak_rmse_baseline_m=rmse(need[~m]),post_weak_rmse_corrected_m=rmse((c-need)[~m]),velocity_rmse_baseline_weak_mps=rmse(target[m]),velocity_rmse_corrected_weak_mps=rmse((q-target)[m]))
 results.append(stats);series.append((t,d,y,pred,p,ci,exitidx))
 fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,constrained_layout=True)
 axs[0].plot(t,y*100,label='实际需要的速度修正（离线真值计算）',color='#228833');axs[0].plot(t,pred*100,label='模型实际给出的弱方向修正',color='#cc3311');axs[0].plot(t,(raw@axis)*100,label='未做方向限制的原始输出',alpha=.4,ls=':',color='#aa3377');axs[0].axhline(0,color='gray',lw=.6);axs[0].set_ylabel('轴向速度修正\n厘米/秒');axs[0].legend(fontsize=9)
 axs[1].plot(t,p,label='当前位置实际需要补的位移',color='#228833');axs[1].plot(t,ci,label='速度修正积分后实际补入的位移',color='#cc3311');axs[1].axhline(0,color='gray',lw=.6);axs[1].set_ylabel('轴向位移\n米');axs[1].legend(fontsize=9)
 for mode,label,color in [('baseline','未补偿','#4477aa'),('weak','补偿后','#cc3311')]:axs[2].plot(t,np.linalg.norm(d[mode+'_position']-d['truth_position'],axis=1),label=label,color=color)
 axs[2].set_ylabel('三维位置误差\n米');axs[2].set_xlabel('相对首个有效窗口的时间 / 秒');axs[2].legend(fontsize=9)
 for ax in axs:ax.axvspan(t[0],t[exitidx-1],alpha=.07,color='#ddaa33');ax.axvline(exitt,ls='--',color='gray',lw=1);ax.grid(alpha=.2)
 axs[0].set_title(name+'：上看速度方向，中看积分，下看最终误差\n浅黄色＝在线检测弱约束期；虚线后＝退出弱约束（不按场景坐标划分）',fontproperties=font,fontsize=12)
 fig.savefig(ROOT/(name+'.png'),dpi=160);plt.close(fig)
 with (ROOT/(name+'_timeseries.csv')).open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['relative_time_s','weak','target_axial_velocity_mps','predicted_axial_velocity_mps','needed_axial_position_m','applied_axial_position_m','baseline_position_error_3d_m','weak_position_error_3d_m'])
  writer.writerows(zip(t,m,y,pred,p,ci,np.linalg.norm(need,axis=1),np.linalg.norm(c-need,axis=1)))
fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);x=np.arange(3)
ax[0].bar(x-.18,[r['target_axial_mean_cmps'] for r in results],.36,label='实际平均需要');ax[0].bar(x+.18,[r['predicted_axial_mean_cmps'] for r in results],.36,label='模型平均给出');ax[0].axhline(0,color='gray');ax[0].set_ylabel('弱约束期平均轴向速度修正 / 厘米每秒');ax[0].legend()
ax[1].bar(x-.18,[r['position_rmse_baseline_m'] for r in results],.36,label='未补偿');ax[1].bar(x+.18,[r['position_rmse_weak_m'] for r in results],.36,label='补偿后');ax[1].set_ylabel('整段三维位置RMSE / 米');ax[1].legend()
for a in ax:a.set_xticks(x,['变差001','变差004','改善006']);a.grid(axis='y',alpha=.2)
fig.savefig(ROOT/'三轨迹对比.png',dpi=160);plt.close(fig)
(ROOT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
# Preserve the exact source-prediction identity; no checkpoints or datasets mutated.
files=[SRC/'metrics.json']+[SRC/f'{next(i for i,r in enumerate(report["trajectories"])if r["trajectory_id"]==n):02d}.npz'for n in wanted]
(ROOT/'source_hashes.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in files},indent=2)+'\n')
lines=['# 第4轮扩散补偿：两条变差轨迹的原因','','日期：2026-12-15。仅分析已保存的第4轮验证预测，不重新推理、不训练、不修改算法、不使用测试集。','','## 结论','','**两条变差轨迹都有“方向常常反了、幅度也偏大”的问题，错误速度修正连续积分约36秒，积成约2米的反向位移。恢复后修正速度归零，但此前积累的位置偏移没有被撤回。** 这比“每次只错一点”更准确：单次输出是厘米/秒量级，持续偏向一侧才造成米级误差。','','三条轨迹均采用同一第4轮模型、同一套标签符号和评价流程；改善006是同类混合场景的对照。','','![总体对比](三轨迹对比.png)','','## 1. 直接证据','','| 指标 | mixed_001 | mixed_004 | mixed_006（改善对照） |','|---|---:|---:|---:|']
for title,key,fmt in [('位置RMSE：未补偿 / m','position_rmse_baseline_m','.3f'),('位置RMSE：补偿后 / m','position_rmse_weak_m','.3f'),('弱约束期平均需要修正 / cm/s','target_axial_mean_cmps','+.2f'),('弱约束期平均实际修正 / cm/s','predicted_axial_mean_cmps','+.2f'),('可比帧中方向相反 / %','wrong_sign_percent','.1f'),('平均绝对幅度：实际 / 需要','amplitude_ratio','.2f'),('末端实际需要补的轴向位移 / m','endpoint_needed_axial_m','+.3f'),('末端实际补入的轴向位移 / m','endpoint_applied_axial_m','+.3f'),('末端三维误差：未补偿 / m','baseline_endpoint_3d_m','.3f'),('末端三维误差：补偿后 / m','weak_endpoint_3d_m','.3f')]:lines.append('| '+title+' | '+' | '.join(format(r[key],fmt)for r in results)+' |')
lines+=['','这里“+”沿各条走廊前进方向：001和006约为世界系(0.866,0.500,0)，004约为(0.707,0.707,0)。轴仅在离线分析中用真值净位移确定，不是新增在线输入。“方向相反”只比较需要与实际修正均超过0.1 cm/s的弱约束帧，避免接近零时符号没有意义；幅度比是绝对幅度均值之比。','','## 2. 三个问题分别回答','','**方向反了吗？** 两条失败轨迹的大部分可比帧确实反了。001需要正向补偿，输出却以负向为主；004的输出在弱约束期间持续为负，绝大部分有效目标为正。006约94%的可比帧方向一致，因此同一代码并非对所有轨迹都反号。','','**幅度太大吗？** 是。001和004的平均绝对输出分别是实际需要的数倍（见表）；004真实需求很小，给出约−5.60 cm/s，既方向不合适，也超过需要。006平均给出+6.59 cm/s，接近需要的+7.53 cm/s。方向正确和幅度合适必须同时满足；单纯限幅不能保证变好。','','**持续累积了吗？** 是，而且可以从保存数据精确复算。001在前35.8秒已累积约−2.262 m，004约−2.009 m；进入非弱约束期后补偿速度为零，位置积分保持原偏移，因此后半段仍明显变差。这是当前离线积分评价的行为，不能据此推断真实滤波器会自动消除或保留同样偏移。','','## 3. 逐条看图','','三行图依次是：①需要与实际的速度修正；②需要与实际补入的位移；③补偿前后位置误差。横轴从首个有效历史窗口算起，非原始录制起点。黄色区由保存的在线弱约束标志确定；虚线后仅表示退出弱约束，不等同于人工指定的立柱位置。','','### mixed_validation_001','','![001](mixed_validation_001.png)','','真实需要的轴向速度修正在弱约束段始终为正，模型输出却多次转为负，负向输出占主导。需要最终补约+0.700 m，却实际补了−2.262 m，末端误差约2.962 m。','','### mixed_validation_004','','![004](mixed_validation_004.png)','','真实速度修正起初有小幅负值，随后主要为小幅正值；模型始终给负向修正。需要最终补约+0.206 m，却实际补了−2.010 m，末端误差约2.216 m。输出不仅没消除小误差，反而制造了更大的反向位置误差。','','### mixed_validation_006：有效对照','','![006](mixed_validation_006.png)','','真实需求与输出主要同为正向，积分需要与实际也接近。最终需要约+2.713 m，实际补约+2.534 m，末端误差由约2.713 m降至0.181 m；但开头仍有局部变差，整体改善不等于每一时刻都改善。','','## 4. 排除项与尚待确认项','','**已确认：**','','- 代码标签是机体系 `Rᵀ(v_truth−v_est)`，推理后转回世界系并加到原速度。此次逐帧核验保存的速度更新等式和位置梯形积分等式，最大偏差均在浮点误差范围；不是本次画图把符号写反。','- 两条失败轨迹raw轴向平均输出已分别为−6.32、−5.65 cm/s，方向错误在投影前就存在。raw与weak的轴向差异主要来自恢复增益渐变；轴向平均绝对差分别仅0.028、0.051 cm/s，但个别恢复帧差异较大，不能逐帧视为完全相同。方向限制不会判断该沿弱方向正向补还是反向补，证据不支持投影器统一翻转符号。','- 三条数据时间戳均单调、字段有限，采样间隔约0.1秒；未发现保存结果时间乱序或积分实现异常。','- 退出弱约束后实际速度补偿为零，主要损害不是持续在正常段新增修正，而是之前错误积分残留。','','另做一个仅用于解释的反事实计算：把已保存的整条速度修正全局反号（不运行模型、不改算法），001和004的位置RMSE分别仍为1.138、1.406 m，均差于未补偿的0.542、0.168 m；006则恶化至4.084 m。这说明**单纯反号也不够，幅度和时间变化同样不合适**，更不能采用全局反号作为修复。\n\n**目前只能推测：** 模型可能未学会区分“需要正向小修正”和“需要反向较大修正”的条件，或训练分布使其对某些窗口输出有偏。仅凭这三条预测无法判断是哪些IMU/偏置特征导致，也不能证明所有训练标签对齐均正确；本次未重新审计原始时间同步、未做特征消融。第4轮能整体改善，也不能证明它对每种误差符号都已泛化。','','## 5. 下一步最值得改的一项','','**优先单独试验短时间窗口的位移一致性损失。** 保留现有网络和方向限制，在原速度残差重建损失之外，约束按真实采样间隔积分后的修正位移，使连续同向的小偏差不再只按单帧损失评价。权重仅用训练/验证集确定，并重点检查这两条的符号和积分偏移是否改善。','','理由：当前总体训练损失下降并未保证整段位置误差下降，而本次确认的直接损害正是持续有偏输出的积分。它有机会同时约束幅度和持续偏置，但**不保证自动解决方向识别**，需要单独验证。暂不建议全局反号、按真值选方向、直接强制回零位移或同时叠加多个改动。此次没有实施任何修改。','','## 6. 复核材料','','- [定量指标](metrics.json)：各阶段统计、输出一致性检查。','- `mixed_validation_00{1,4,6}_timeseries.csv`：逐帧目标、预测、积分、误差。','- [输入哈希](source_hashes.json)：原始预测来源校验。','- [复算脚本](analyze.py)：只读原始预测，报告输出到本目录。','','实现依据：`learning_compensation/data/prepare.py`中标签构建；`training/trajectory_validation.py::evaluate`中raw/weak转换与保存；`runtime/direction.py::restrict_body_residual`中弱方向投影；`evaluation/evaluate.py::integrate_residual`中梯形积分。']
(ROOT/'原因分析报告.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(results,ensure_ascii=False,indent=2))
