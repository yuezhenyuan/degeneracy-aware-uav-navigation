from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'server_results';top=json.loads((D/'experiment_complete.json').read_text());seeds=top['seeds']
lines=['# 部署一致速度监督：受控实验总结','','日期：2026-12-15。网络、训练/验证划分、归一化和验证口径不变，未使用测试集，原有结果均保留。','','## 1. 假设核验','','低噪声x0输入确实携带标签信息，这是扩散训练机制；不能直接称为数据泄漏。A模型第3轮在这组训练诊断样本上，低噪声重建误差0.1235，部署DDIM误差0.3508，存在训练—部署任务差异。','','但第100轮在训练诊断样本上的部署误差0.00970，已接近低噪声重建0.00923；验证部署误差仍为0.623。因此“它只会从含答案输入重建、不会从纯噪声预测”的强假设不成立。打乱历史条件会明显增大误差，模型实际使用了条件。证据更支持条件映射泛化差距，但不能确定唯一原因。这里每轨迹均匀取8窗口，合计训练640、验证160，数值均为物理弱方向误差按训练速度方差归一化。','','[完整探针与图](假设核验.md)','','## 2. 唯一新增项','','A：原x0损失＋短窗位移损失。B：A＋部署输出速度监督，新增权重固定1.0。',r'\[L_B=L_{x_0}+1.0L_{disp}+1.0L_{deploy},\qquad L_{deploy}=\frac{1}{3N\sigma_v^2}\sum_i\|W_i(\sigma_y\odot\mathrm{DDIM}_{\theta}^{10}(X_i;z_{17})+\mu_y-y_i)\|_2^2.\]',
 '',r'其中 $W_i=I-P_{body,i}$（几何无效则为零）；$y_i=R_i^\top(v_i^{gt}-v_i^{est})$；$\sigma_v^2$是训练集三个标签方差的均值，本次为0.0031811155 (m/s)²。预测与标签均在同一机体系、同一时刻、同一弱方向限制后比较。',
 '', '部署路径从原predict内部固定纯高斯噪声（seed17）开始，不含标签；标签仅用于最终误差。保留10步DDIM完整计算图，反归一化与投影均可向预测反传。网络仍为29,699参数。',
 '', '新增监督使用原打乱批次：每轮全部66,543个训练窗口都被监督，按窗口采样而非轨迹等权；连续片段只用于原有位移损失。原始重建批次、连续片段采样及推理均保持原定义。CUDA检测表明新增分支不消耗主训练全局随机状态。',
 '', '小规模GPU检查：真实256批次的各分支梯度有限，B预热后每批约0.017秒，A约0.011秒；峰值分配约592 MiB。初始B重建损失约0.989、部署监督约0.874，量级接近，没有在查看验证结果后调整权重。CPU轻量9项测试通过。',
 '', 'A控制复现：关闭新监督，复跑第1轮的全部验证指标与归档A完全一致，因此seed7直接复用已完成100轮的A对照。B从相同种子7重新初始化训练100轮，两者都按验证位置RMSE选权重。','','## 3. 全部20条验证结果']
for seed in seeds:
 r=json.loads((D/f'comparison_seed{seed}/summary.json').read_text());rows=list(csv.DictReader((D/f'comparison_seed{seed}/all20.csv').open()))
 lines+=['',f'### 种子{seed}：A第{r["A_epoch"]}轮，B第{r["B_epoch"]}轮','','| 指标 | A | B |','|---|---:|---:|']
 for label,key in [('三维位置RMSE/m','position_rmse_3d_m'),('弱方向位置RMSE/m','position_rmse_weak_m'),('三维速度RMSE/m/s','velocity_rmse_3d_mps'),('平均末端误差/m','endpoint_error_mean_m')]:lines.append(f'| {label} | {r["A"][key]:.5f} | {r["B"][key]:.5f} |')
 lines += [f'| 比未补偿更差的轨迹 | {r["A_worsened"]} | {r["B_worsened"]} |',f'| 方向错误 / 共同目标帧 | {r["A_direction"]["wrong_percent_of_common_target_frames"]:.2f}% | {r["B_direction"]["wrong_percent_of_common_target_frames"]:.2f}% |',f'| 近零输出 / 共同目标帧 | {r["A_direction"]["abstain_percent"]:.2f}% | {r["B_direction"]["abstain_percent"]:.2f}% |', '',f'B相对A位置RMSE变化：{-100*r["position_improvement_fraction"]:+.2f}%（负数表示更好）。', '', '方向错误在真实弱方向残差>0.1 cm/s的共同目标帧内统计；预测也超过0.1 cm/s且与真实目标点积为负，记为错误；另外报告近零输出比例，避免用不修正掩盖反向问题。', '', '| 全部验证轨迹 | 未补偿RMSE/m | A/m | B/m | A方向错误帧 | B方向错误帧 |','|---|---:|---:|---:|---:|---:|']
 for q in rows:lines.append(f'| {q["trajectory"]} | {float(q["uncompensated_rmse_m"]):.4f} | {float(q["A_position_rmse_m"]):.4f} | {float(q["B_position_rmse_m"]):.4f} | {q["A_wrong_direction_frames"]} | {q["B_wrong_direction_frames"]} |')
 lines+=['','相对A改善：'+', '.join(r['improved_vs_A']),'','相对A退步：'+', '.join(r['regressed_vs_A']),'',f'![全部20条](server_results/comparison_seed{seed}/all20.png)']
 for name in ['mixed_validation_001','mixed_validation_004','mixed_validation_006']:lines+=['',f'![{name}](server_results/comparison_seed{seed}/{name}.png)']
if not top['gate_passed']:
 lines+=['','## 4. 结论与停止位置','','单种子未通过预先固定的明确收益门槛，**不追加两个种子，不继续调整权重或扩大实验**。门槛在训练前记录：位置RMSE至少改善5%，速度/末端/变差轨迹数量及方向错误率不能恶化。', '', '这只说明当前权重1、当前数据与seed7下，该新增项未带来明确综合收益；不能推广为所有权重或所有数据均无效。应保留A与B全部结果，不替换原方案。']
else:
 lines+=['','## 4. 稳定性检查','','首种子通过门槛后才增加11和23，每个种子均成对训练A/B，结果均列出，没有只保留最好种子。三个种子仅是稳定性证据，不等同于统计显著性证明。']
lines+=['', '目前未证明方向错误仅由带噪标签的答案信息造成；训练条件到真实残差的可泛化映射、条件覆盖和标签可辨识性仍待进一步分析。本轮不新增架构或其他损失。', '', '所有结论仅为验证集离线补偿，不代表独立测试集或导航闭环效果。','','## 5. 保存位置与代码','','服务器结果：`/home/yunqi/DARD-Nav/training_runs/inference_supervision_20261215_001/`。B种子7权重位于 `B_seed7/best_position.pt`。原A和首轮第4轮模型保持原目录。', '', '- 新监督：`learning_compensation/training/inference_supervision.py::InferenceSupervision.loss`。','- 可选训练分支：`training/formal.py::train`。','- 探针：`training/inference_preflight.py`和本报告目录`physical_probe.py`。','- 全轨迹方向统计：`evaluation/inference_direction.py`。','- 独立控制与收益门槛：本报告目录`driver.py`；自动取回结果：`collect_results.py`。']
(P/'实验总结.md').write_text('\n'.join(lines)+'\n')
# Objective/validation curves use the full completed histories, no selected epochs omitted.
a=Path('/home/butterfly/nav_ws/reports/displacement_ablation_20261215/server_results/displacement/history.jsonl')
ha=[json.loads(l)for l in a.read_text().splitlines()];hb=[json.loads(l)for l in(D/'B_seed7/history.jsonl').read_text().splitlines()]
fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
axs[0].semilogy([r['epoch']for r in ha],[r['training_reconstruction_mse']for r in ha],label='A x0 MSE')
axs[0].semilogy([r['epoch']for r in hb],[r['training_reconstruction_mse']for r in hb],label='B x0 MSE')
axs[0].semilogy([r['epoch']for r in hb],[r['training_inference_mse']for r in hb],label='B deployed loss (different scale)');axs[0].set_ylabel('Training objective')
for h,label in [(ha,'A'),(hb,'B')]:axs[1].plot([r['epoch']for r in h],[r['validation_position_rmse_m']for r in h],label=label)
axs[1].set_ylabel('Validation position RMSE / m')
for ax in axs:ax.set_xlabel('Epoch');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.savefig(P/'training_vs_validation.png',dpi=150);plt.close(fig)
with(P/'实验总结.md').open('a')as f:f.write('\n![训练与验证曲线](training_vs_validation.png)\n')
print(P/'实验总结.md')
