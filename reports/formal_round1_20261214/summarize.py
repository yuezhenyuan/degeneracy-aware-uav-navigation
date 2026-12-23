from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent;a=root/'artifacts';fig=root/'figures';fig.mkdir(exist_ok=True)
load=lambda n:json.loads((a/n).read_text())
s=load('final_summary.json');d=load('validation_best_position/metrics.json');h=[json.loads(l) for l in (a/'history.jsonl').read_text().splitlines() if l.strip()];env=load('environment.json')
assert len(h)==100 and h[-1]['epoch']==100
names={'smooth':'光滑走廊','mixed':'光滑→立柱','turn_mixed':'缓慢转动混合','pillars':'全程有柱'}
group=lambda n: next(k for k in ['turn_mixed','smooth','mixed','pillars'] if n.startswith(k+'_'))
pct=lambda b,w:100*(1-w/b) if b else 0
rows=[];stages={k:[0.,0.,0] for k in ['weak','other']}
for i,r in enumerate(d['trajectories']):
 b=r['metrics']['baseline'];w=r['metrics']['weak'];raw=r['metrics']['raw']
 with np.load(a/'validation_best_position'/f'{i:02d}.npz') as z:
  eb=np.linalg.norm(z['baseline_position']-z['truth_position'],axis=1);ew=np.linalg.norm(z['weak_position']-z['truth_position'],axis=1)
  for k,m in [('weak',z['weak_mask']),('other',~z['weak_mask'])]:
   stages[k][0]+=float((eb[m]**2).sum());stages[k][1]+=float((ew[m]**2).sum());stages[k][2]+=int(m.sum())
  worse=float(np.mean(ew>eb+.01)*100)
 rows.append(dict(trajectory=r['trajectory_id'],scene=group(r['trajectory_id']),samples=r['samples'],duration_s=r['end_s']-r['start_s'],baseline_position_rmse_m=b['position_rmse_3d_m'],raw_position_rmse_m=raw['position_rmse_3d_m'],weak_position_rmse_m=w['position_rmse_3d_m'],improvement_percent=pct(b['position_rmse_3d_m'],w['position_rmse_3d_m']),baseline_endpoint_m=b['endpoint_error_3d_m'],weak_endpoint_m=w['endpoint_error_3d_m'],worse_by_over_1cm_frame_percent=worse))
with (root/'trajectory_details.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
groups=[]
for k in names:
 rr=[r for r in d['trajectories'] if group(r['trajectory_id'])==k];n=sum(r['samples'] for r in rr)
 scores={v:np.sqrt(sum(r['metrics'][v]['position_sse'] for r in rr)/n) for v in ['baseline','raw','weak']}
 improve=sum(r['metrics']['weak']['position_rmse_3d_m']<r['metrics']['baseline']['position_rmse_3d_m']-1e-8 for r in rr)
 groups.append((k,len(rr),n,scores,improve))
fig1,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
e=[r['epoch'] for r in h]
axes[0].semilogy(e,[r['training_loss'] for r in h]);axes[0].set_title('Training clean residual MSE')
for ax,key,base,title in [(axes[1],'position_rmse','position_rmse_3d_m','Validation position RMSE / m'),(axes[2],'velocity_rmse','velocity_rmse_3d_mps','Validation velocity RMSE / (m/s)')]:
 suffix='_m' if key.startswith('position') else '_mps'
 ax.plot(e,[r['validation_'+key+suffix] for r in h],label='weak');ax.plot(e,[r['raw_validation_'+key+suffix] for r in h],label='raw');ax.axhline(d['metrics']['baseline'][base],ls='--',color='gray',label='baseline');ax.axvline(4,ls=':',color='green');ax.set_title(title);ax.legend()
for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.25)
fig1.savefig(fig/'training_summary.png',dpi=150);plt.close(fig1)
fig2,ax=plt.subplots(figsize=(11,4),constrained_layout=True);x=np.arange(20);ax.bar(x-.18,[r['baseline_position_rmse_m'] for r in rows],.36,label='baseline');ax.bar(x+.18,[r['weak_position_rmse_m'] for r in rows],.36,label='weak, epoch 4');ax.set_xticks(x,[r['trajectory'].replace('_validation_','-') for r in rows],rotation=60,ha='right',fontsize=8);ax.set_ylabel('3D position RMSE / m');ax.legend();ax.grid(axis='y',alpha=.2);fig2.savefig(fig/'trajectory_comparison.png',dpi=160);plt.close(fig2)
b=d['metrics']['baseline'];w=d['metrics']['weak'];raw=d['metrics']['raw']
lines=['# DARD-Nav 第一轮正式训练结果报告','','日期：2026-12-14。依据服务器已保存日志、验证指标和逐轨迹预测整理；未重新训练、未使用测试集。','','## 1. 结论','','**训练完成100轮。第4轮位置最优模型在验证集将整段三维位置RMSE从2.405 m降至1.917 m，改善20.3%。但部分轨迹明显变差，后期验证指标退步，目前应保留为有效的第一轮离线基线，不能据此宣称闭环导航性能提升。**','','## 2. 数据与配置','','| 项目 | 实际配置 |','|---|---|','| 训练/验证/测试轨迹 | 80 / 20 / 20 |','| 对应窗口数 | 66,543 / 16,502 / 17,073 |','| 场景（训练/验证/测试） | 光滑30/8/8；混合25/6/6；转动混合15/4/4；有柱10/2/2 |','| 输入与输出 | [B,200,38]历史输入 → [B,3]机体系速度残差，单位m/s |','| 网络 | 单层GRU隐藏64 + 条件去噪MLP，29,699参数 |','| 扩散/推理 | 100步训练扩散；10步确定性DDIM；固定推理种子17 |','| 优化 | AdamW；学习率0.001；权重衰减0.01；梯度裁剪1.0 |','| 训练 | 100轮；Batch 256；Seed 7；FP32；无学习率调度 |',f'| 环境 | Python 3.12.3；PyTorch {env["torch"]}；CUDA {env["cuda_build"]}；RTX 6000D GPU 0 |',f'| 耗时与显存 | 训练进度累计约366.6秒（不含环境安装）；100轮日志耗时合计{sum(r["epoch_duration_s"] for r in h):.1f}秒；PyTorch峰值分配约{max(r["gpu_peak_allocated_mib"] for r in h):.1f} MiB |','','归一化仅拟合训练集，完整轨迹划分不变。输入由历史IMU、估计速度/相对姿态/偏置/重力及在线几何信息组成，不包含真值。真值只用于残差标签和离线评价。原定位算法、网络结构及干净残差重建MSE损失保持不变。','','## 3. 统一验证结果','','下表均为20条验证轨迹、16,502个窗口。raw与weak使用同一个第4轮权重和相同预测；weak额外按在线可靠方向矩阵的补矩阵限制补偿。','','| 指标 | 未补偿 | raw补偿 | weak主方法 | weak相对未补偿改善 |','|---|---:|---:|---:|---:|']
for label,key in [('三维位置RMSE / m','position_rmse_3d_m'),('弱方向位置RMSE / m','position_rmse_weak_m'),('三维速度RMSE / (m/s)','velocity_rmse_3d_mps'),('平均末端误差 / m','endpoint_error_mean_m')]:lines.append(f'| {label} | {b[key]:.4f} | {raw[key]:.4f} | {w[key]:.4f} | {pct(b[key],w[key]):.1f}% |')
lines+=['',f'相对raw，weak的三维位置RMSE进一步改善{pct(raw["position_rmse_3d_m"],w["position_rmse_3d_m"]):.2f}%，增益较小。主要整体改善来自学习补偿；方向限制的另一作用是保护可靠方向。','','评价口径：位置RMSE按全部有效窗口的三维误差平方汇总后开方，非三个坐标RMSE的平均；平均末端误差为20条轨迹末端欧氏误差的均值。弱方向指标仅在几何有效且至少一方向增益<0.99时统计投影误差，共10,852帧。','','每条轨迹从第一个有效历史窗口开始，用原估计位置作为共同起点，对世界系速度修正按实际时间间隔做梯形积分；不拼接轨迹，不用真值重置。原始位置加上修正积分，**不是**将补偿后的速度从头完全重积分。窗口预热前的数据不在此评价范围内。','','## 4. 各场景表现','','| 场景 | 条数 | 未补偿位置RMSE / m | raw / m | weak / m | weak改善 | 改善条数 |','|---|---:|---:|---:|---:|---:|---:|']
for k,n,count,sc,im in groups:lines.append(f'| {names[k]} | {n} | {sc["baseline"]:.4f} | {sc["raw"]:.4f} | {sc["weak"]:.4f} | {pct(sc["baseline"],sc["weak"]):.1f}% | {im}/{n} |')
improved=[r for r in rows if r['improvement_percent']>1e-5];worsened=[r for r in rows if r['improvement_percent']< -1e-5]
lines+=['',f'逐轨迹结果：**{len(improved)}条改善，{len(worsened)}条变差，{20-len(improved)-len(worsened)}条基本不变**。全程有柱2条保持原精度，符合可靠方向退出补偿的预期；其他场景不能保证每条轨迹受益。','','变差轨迹全部保留如下（百分比为误差增加比例）：','','| 轨迹 | 未补偿RMSE / m | weak RMSE / m | 增加 |','|---|---:|---:|---:|']
for r in worsened:lines.append(f'| {r["trajectory"]} | {r["baseline_position_rmse_m"]:.4f} | {r["weak_position_rmse_m"]:.4f} | {-r["improvement_percent"]:.1f}% |')
lines+=['','其中 mixed_validation_004 从约0.168 m增至1.739 m，mixed_validation_001 从约0.542 m增至2.167 m，说明模型会对原本误差较小的退化轨迹产生过度补偿。小基线下百分比容易放大，应同时看绝对误差。具体由哪些输入或输出偏差造成，尚未做因果消融，不能直接归因于退化切换。','','## 5. 训练过程与模型选择','','| 模型/轮次 | 验证位置RMSE / m | 验证速度RMSE / (m/s) | 平均末端误差 / m |','|---|---:|---:|---:|']
for title,idx in [('速度最优：第1轮',0),('位置最优：第4轮',3),('最后一轮：第100轮',99)]:
 r=h[idx];lines.append(f'| {title} | {r["validation_position_rmse_m"]:.4f} | {r["validation_velocity_rmse_mps"]:.4f} | {r["validation_endpoint_error_m"]:.4f} |')
lines += ['',f'训练MSE由第1轮{h[0]["training_loss"]:.6f}降至第100轮{h[-1]["training_loss"]:.6f}，但后者位置RMSE为3.001 m，较未补偿恶化约{(h[-1]["validation_position_rmse_m"]/b["position_rmse_3d_m"]-1)*100:.1f}%。这表明训练损失与整轨迹位置目标存在偏离，并表现出泛化退步；“过拟合”是合理解释之一，但不能仅凭曲线确定唯一原因。','','选择 **best_position.pt（第4轮）** 作为本轮位置补偿模型；best_velocity.pt（第1轮）保留作速度指标对照。last.pt用于断点续训，不作为最佳效果模型。三个权重均已保存，last包含优化器及随机数状态。','','![训练与验证曲线](figures/training_summary.png)','','![逐轨迹位置RMSE](figures/trajectory_comparison.png)','','## 6. 局限与下一步','','已验证：GPU前后向、完整DDIM、有限梯度、反归一化与随机状态恢复通过；训练100轮正常完成。已有11项轻量测试通过。','','尚未验证：独立测试集结果、不同训练随机种子的稳定性、补偿不确定性、逐阶段因果机制、在线单样本延迟、滤波器协方差一致性及导航成功率。本轮只做离线速度叠加和位置修正积分，没有向FAST-LIO内部状态融合，也没有重新运行仿真。','','下一步优先固定第4轮模型，统一评估独立20条测试轨迹一次，不按测试结果继续选权重。随后检查上述6条变差轨迹的持续速度修正和恢复时段；若需改进训练目标，单独比较短窗位移一致性损失，不同时变更网络和规划器。','','## 7. 文件与复现依据','','服务器结果：`/home/yunqi/DARD-Nav/training_runs/formal_001_20261214/`。','','- `best_position.pt`、`best_velocity.pt`、`last.pt`：三个权重。','- `config.json`、`split.json`、`normalization.json`、`environment.json`、`source_version.json`：配置、划分、归一化、环境和源码哈希。','- `history.jsonl`：100轮完整指标；`final_summary.json`：最终汇总。','- `validation_best_position/metrics.json`及`00–19.npz/png`：20条验证轨迹的指标、预测和曲线。','','本报告附带：[逐轨迹明细CSV](trajectory_details.csv)、[原始汇总](artifacts/final_summary.json)、[100轮日志](artifacts/history.jsonl)。原文件只读复制到独立报告目录，不包含模型权重复制。','','代码依据：`learning_compensation/models/diffusion.py::{loss,predict}`，`runtime/direction.py::restrict_body_residual`，`training/formal.py::train`，`training/trajectory_validation.py::{evaluate,trajectory_scores,aggregate_scores}`，`evaluation/evaluate.py::integrate_residual`。']
(root/'训练结果报告.md').write_text('\n'.join(lines)+'\n')
# Input receipt enables later verification of the reported numbers.
files=[a/'final_summary.json',a/'history.jsonl',a/'validation_best_position/metrics.json',a/'config.json',a/'split.json']
(root/'report_sources_sha256.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print(root/'训练结果报告.md');print('groups',groups);print('improved/worsened',len(improved),len(worsened))
