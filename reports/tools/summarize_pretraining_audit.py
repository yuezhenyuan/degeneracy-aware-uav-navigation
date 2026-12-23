#!/usr/bin/env python3
"""Create reports from read-only census and the preserved prior integrity audit."""
from pathlib import Path
import json,csv,hashlib,shutil
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports';VAL=OUT/'validation_20261214_001'
PRIOR=Path('/media/butterfly/软件/第二篇小论文相关数据/data_check/20261210_full_001')
r=json.loads((VAL/'window_census.json').read_text()); assert r['completed']==120
rows=r['rows']; summary=json.loads((VAL/'window_census_summary.json').read_text()); mini=json.loads((VAL/'minimal_check.json').read_text())
prior=list(csv.DictReader((PRIOR/'final_trajectories.csv').open())); byid={v['run_id']:v for v in prior}
for name in ['final_summary.json','final_trajectories.csv']:shutil.copyfile(PRIOR/name,VAL/('prior_'+name))
scenes=['smooth','mixed','turn_mixed','pillars'];splits=['train','validation','test'];cn=['光滑走廊','光滑→立柱','缓慢转动混合','全程有柱']; colors=['#5175bc','#e6a23c','#4caa91']
plt.rcParams['font.family']=['Noto Sans CJK JP','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
for k,s in enumerate(splits):axes[0,0].bar(np.arange(4)+(k-1)*.24,[sum(v['scene']==scene and v['split']==s for v in rows) for scene in scenes],width=.24,label=s,color=colors[k])
axes[0,0].set_xticks(range(4));axes[0,0].set_xticklabels(cn);axes[0,0].set_title('完整轨迹分配（不是窗口随机划分）');axes[0,0].legend()
noise=['ideal','low','current','high']
for k,s in enumerate(splits):axes[0,1].bar(np.arange(4)+(k-1)*.24,[sum(v['noise']==n and v['split']==s for v in rows) for n in noise],width=.24,label=s,color=colors[k])
axes[0,1].set_xticks(range(4));axes[0,1].set_xticklabels(noise);axes[0,1].set_title('传感器受控扰动档位')
axes[1,0].hist([float(v['duration_s']) for v in prior],bins=15,color=colors[0]);axes[1,0].set_xlabel('原始记录时长 / s');axes[1,0].set_ylabel('轨迹数')
axes[1,1].boxplot([[float(v['position_rmse_m']) for v in prior if v['scene']==s] for s in scenes],labels=cn,showfliers=True);axes[1,1].set_yscale('log');axes[1,1].set_ylabel('原定位三维位置 RMSE / m（对数轴）');axes[1,1].set_title('米级误差保留，不能按误差筛除')
fig.savefig(OUT/'figures/dataset_overview.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
axes[0,0].boxplot([[v['velocity_residual_rmse_mps'] for v in rows if v['scene']==s] for s in scenes],labels=cn);axes[0,0].set_yscale('log');axes[0,0].set_ylabel('速度残差三维 RMSE / (m/s)');axes[0,0].set_title('逐轨迹、有效标签端点')
for scene,label in zip(scenes,cn):
    rr=[v for v in rows if v['scene']==scene]
    axes[0,1].scatter([v['velocity_residual_rmse_mps'] for v in rr],[float(byid[v['run_id']]['position_rmse_m']) for v in rr],s=17,label=label)
axes[0,1].set_xscale('log');axes[0,1].set_yscale('log');axes[0,1].set_xlabel('速度残差 RMSE / (m/s)');axes[0,1].set_ylabel('原定位位置 RMSE / m');axes[0,1].legend(fontsize=8)
for i,scene in enumerate(scenes):
    rr=[v for v in rows if v['scene']==scene];axes[1,0].scatter([i]*len(rr),[max(1e-12,v['ratio_median']) for v in rr],s=16,alpha=.7)
axes[1,0].set_xticks(range(4));axes[1,0].set_xticklabels(cn);axes[1,0].set_yscale('log');axes[1,0].axhline(.003,color='r',linestyle='--',label='进入阈值');axes[1,0].axhline(.01,color='g',linestyle=':',label='退出阈值');axes[1,0].set_ylabel('每轨迹 scan_ratio 中位数');axes[1,0].legend(fontsize=8)
counts=[summary['valid_windows_by_split'][s] for s in splits];axes[1,1].bar(splits,counts,color=colors)
for i,n in enumerate(counts):axes[1,1].text(i,n,str(n),ha='center',va='bottom')
axes[1,1].set_ylim(0,max(counts)*1.14);axes[1,1].set_ylabel('可切窗端点数');axes[1,1].set_title('按当前因果历史/真值覆盖规则统计')
fig.savefig(OUT/'figures/residual_geometry.png',dpi=160);plt.close(fig)
# Historical comparison is evidence of objective mismatch, not new-model performance.
with np.load(ROOT/'runs/learning_direction_stage1_001/evaluation/01_test.npz') as d: old={k:d[k] for k in d.files}
with np.load(ROOT/'runs/learning_diffusion_smoke_001/prepared/smooth_90/windows.npz') as d:truth=d['truth_position'];tt=d['t']
assert np.array_equal(tt,old['t'])
fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
for key,label in [('baseline_position','原定位'),('raw_position','原始扩散补偿'),('direction_limited_position','弱方向扩散补偿')]:ax.plot(tt,np.linalg.norm(old[key]-truth,axis=1)*100,label=label)
ax.axvspan(7.95,19.35,color='red',alpha=.08,label='历史已知弱方向补偿变差区间');ax.set_xlabel('原轨迹时间 / s');ax.set_ylabel('三维位置误差 / cm');ax.set_title('历史90°轨迹（旧权重；不能作为新批训练效果）');ax.legend(fontsize=8)
fig.savefig(OUT/'figures/historical_compensation.png',dpi=160);plt.close(fig)
# Machine-readable stats, fixed recommended trajectory lists (not a trainer split).
with (VAL/'usable_windows.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(VAL/'trajectory_lists.json').write_text(json.dumps({s:[dict(run_id=v['run_id'],raw_directory=byid[v['run_id']]['directory'],valid_window_endpoints=v['valid_windows'],psd_review=byid[v['run_id']]['psd_review'],state_step_review=byid[v['run_id']]['state_step_review']) for v in rows if v['split']==s] for s in splits},ensure_ascii=False,indent=2))
sourcepaths=['models/diffusion.py','data/features.py','data/prepare.py','data/dataset.py','data/ros_messages.py','runtime/direction.py','runtime/predictor.py','runtime/ros_node.py','training/train.py','configs/diffusion.json','configs/corridor.json']
(VAL/'source_sha256.json').write_text(json.dumps({p:hashlib.sha256((ROOT/'learning_compensation'/p).read_bytes()).hexdigest() for p in sourcepaths},indent=2))
# Dataset-level label moments are audit statistics, not saved training normalization.
tr=[v for v in rows if v['split']=='train']; n=sum(v['valid_windows'] for v in tr)
mean=sum(v['valid_windows']*np.array(v['label_mean_mps']) for v in tr)/n
second=sum(v['valid_windows']*(np.array(v['label_std_mps'])**2+np.array(v['label_mean_mps'])**2) for v in tr)/n
std=np.sqrt(np.maximum(second-mean**2,0))
scene_table='\n'.join('| %s | %s | %s | %s | %s | %.4f / %.4f / %.4f | %.5f |' % (label,*[sum(v['scene']==s and v['split']==sp for v in rows) for sp in splits],sum(v['valid_windows'] for v in rows if v['scene']==s),*np.quantile([float(v['position_rmse_m']) for v in prior if v['scene']==s],[0,.5,1]),np.median([v['velocity_residual_rmse_mps'] for v in rows if v['scene']==s])) for s,label in zip(scenes,cn))
noise_table='\n'.join('| %s | %s | %s | %s | %s |'%(s,*[sum(v['noise']==s and v['split']==sp for v in rows) for sp in splits],sum(v['noise']==s for v in rows)) for s in noise)
win_table='\n'.join('| %s | %d | %d | %d |'%(s,sum(v['raw_states'] for v in rows if v['split']==s),summary['valid_windows_by_split'][s],sum(v['skipped_windows'] for v in rows if v['split']==s)) for s in splits)
gaps=summary['gapped_evaluation_runs']
main=r'''# 扩散定位补偿正式训练前审查

日期：2026-12-14。审查工作区HEAD为 `a665f2aed38a721f3c084d3a9eb8cf9d5095bf45`，另有此前未提交的采集/方向补偿代码。本报告审查的是**当前工作区实际文件**，关键源码指纹保存在 [source_sha256.json](validation_20261214_001/source_sha256.json)，不能只凭HEAD重现这些未提交文件。

## 结论

**没有发现P0级问题，现有数据与扩散实现具备正式训练条件。** 不需要重新采集。当前还有一项常规准备：120条原始bag尚未整体导出成训练窗口和训练器格式的固定split；之后按已有export→prepare→make-split流程处理即可，不是要求重采或修改算法。本次没有生成整批训练数据、没有启动正式训练或仿真。

网络输入B×200×38，GRU条件编码B×64，去噪MLP输入B×83，最终输出B×3的估计机体系速度残差。唯一训练损失是**干净标准化残差重建MSE（x0参数化）**，不是噪声预测MSE。推理为100训练扩散步对应的10步确定性DDIM。当前只有离线补偿和在线影子速度发布，未接入滤波器内部或导航闭环。

最应避免的论文误述：不能把该版本写成“预测噪声的DDPM损失”；不能把raw默认模式写成已强制弱方向补偿；不能把速度改善等同整段位置改善；不能把旧5轨迹smoke结果写成新120条正式实验结果。

## 1. 数据与审查边界

原数据：`/media/butterfly/软件/第二篇小论文相关数据/采集数据`，工作区链接 `runs/collection_v1`。本次数据盘以 **ro,norecover只读挂载**；所有新统计、8窗口测试夹具、报告与图放在 `reports/`。没有写原始bag、manifest、权重、已有评估结果或paper/。

复用2026-12-10体检的最终裁定，而不是带119条误报的初稿：`data_check/20261210_full_001/final_summary.json`、`final_trajectories.csv`、`adjudication.json`。关键结果副本在 [prior_final_summary.json](validation_20261214_001/prior_final_summary.json)。此前已对120条全量封存SHA、索引、状态/audit检查；24条分层抽查原始全流。本次不重复28GB哈希或LiDAR点级检查，而是读取**全部120条的IMU、真值、估计状态及audit**，验证有限性/严格时间递增，并统计当前切窗规则与残差。LiDAR完整性继续由此前哈希核验及采集验收支持。

### 1.1 实际规模、划分与可用窗口

- 120个轨迹目录、120个attempt_001、120个封存完成标记；无采集失败、原始损坏或未关闭bag。
- 3157个文件约28.46 GiB，120个bag约28.42 GiB；bag最小/中位/最大163.7/215.0/401.2 MiB。
- IMU 2,107,659；LiDAR 105,345；真值2,107,812；Odometry与audit各102,519，严格同扫描配对。
- 80训练/20验证/20测试已在采集清单固定；不是每次训练随机划分。独立组数120，噪声种子120，无跨集合完整运动组重复。

| 集合 | 原始配对状态 | 可切有效窗口 | 被现有规则跳过 |
|---|---:|---:|---:|
WIN_TABLE

**总计 VALID_COUNT 个有效窗口端点，跳过 SKIP_COUNT 帧。** 这是按现有历史覆盖、时间间隔与真值边界规则只读统计的数量，不是声称磁盘上已生成相应x.npy。全部原始数值有限，旋转可转换；8个端点另调用真实build_window验证。每条窗口数量和原因见 [usable_windows.csv](validation_20261214_001/usable_windows.csv)。按该数量展开float32输入预计约 WINDOW_GIB GiB，不含标签与派生日志。

L=200、100Hz、跨度1.99s；stride_scans=1，约每0.1s一个端点，相邻窗口约95%重叠。每条开头通常跳过20个定位端点，保证历史中有完整**定位状态**，不是仅有原始IMU。102,519个状态不能直接视为训练样本。历史旧5轨迹已准备窗口为905/450/227（train/validation/test），与本批分开。

| 场景 | 训练轨迹 | 验证轨迹 | 测试轨迹 | 有效窗口 | 原定位位置RMSE最小/中位/最大 m | 逐轨迹速度残差RMSE中位 m/s |
|---|---:|---:|---:|---:|---|---:|
SCENE_TABLE

位置RMSE来自上次统一真值覆盖范围，速度残差统计来自本次有效窗口端点；两者时间区间略有差别，表中不把它们作为严格同区间的算法对比。

| 噪声档位 | train | validation | test | 总计 |
|---|---:|---:|---:|---:|
NOISE_TABLE

理想10条、低31条、当前40条、高39条。三档峰值速度0.35/0.60/0.85m/s各40条；速度过程匀速主段40、加速后巡航39、分段加减速41；退化时长档短35、中35、长36、无14。朝向覆盖0/15/22.5/30/45/60/67.5/75/90°。验证/测试含训练角度之间的插值组合。

场景是120m×6m×4m规定运动走廊，行程28–38m，LiDAR15m，转动仅缓慢yaw。**本批不含“入口障碍区→40m退化通道→出口障碍区”的EGO动力学闭环任务。** 噪声是现有受控扰动，不应称为MID360已标定真实噪声；白噪声参数是单样本标准差，偏置游走乘sqrt(dt)，未重复进行采样率换算。配置与现实现见 [data_collection/README.md](../data_collection/README.md)、[sensor_node.py:70](../data_collection/sensor_node.py#L70)。

原始在线几何阶段统计：正常37,043帧、退化65,236帧、恢复240帧，几何无效0帧；本次有效窗口中63,355帧的最小可靠增益<0.99（约63.3%）。scan_ratio范围约5.83e-6至0.09388；这些是实际扫描几何结果，不是按场景坐标生成的标签。有效标签速度残差模长最大0.7453m/s，低于现有在线2m/s拒绝边界，但不代表新模型预测一定不会越界。

![数据分布](figures/dataset_overview.png)

![速度残差和几何指标](figures/residual_geometry.png)

### 1.2 字段、频率与时序

| 数据 | 实际话题/文件 | 字段/维度 | 频率与时间 |
|---|---|---|---|
| IMU | /sim/imu | angular_velocity3、linear_acceleration3 | 约200Hz；header.stamp，rad/s与m/s² |
| LiDAR | /sim/lidar | PointCloud2的x/y/z/intensity四个float32字段，点数可变 | 约10Hz；header.stamp为整帧时间，未提供逐点时间；网络不直接吃点云 |
| 估计 | /Odometry | p3、q_xyzw4、世界速度3 | 约10Hz，与audit严格同stamp |
| 几何/惯性估计审计 | /fast_lio/update_audit | 后验偏置、重力、可靠矩阵9、有效性、比值、方向增益等 | 每定位扫描 |
| 真值 | /sim/ground_truth | p3、q_xyzw4、世界速度3（适配器使用10维） | 约200Hz，仅标签/离线评测 |
| 合并状态 | 派生streams.npz中的state | p3+q4+v3+bg3+ba3+g3+矩阵9+valid1+ratio1=30 | 相对整数ns原点的float64秒 |
| 训练输入 | 派生x.npy | N×200×38，float32 | 当前批次尚未全量写出 |
| 标签/评估 | 派生windows.npz | y N×3；t N；rotation N×3×3；p/v/真值p/v/弱方向 N×3；valid/gain N | 当前批次尚未全量写出 |

原始时间戳是ROS整数秒/纳秒，代码先减整数ns原点再转浮点秒，避免epoch大数精度损失。[prepare.py:19](../learning_compensation/data/prepare.py#L19) `export`。输入使用前值保持，明确禁止未来样本填历史；真值标签用两侧真值速度线性插值。现有200Hz传感器与100Hz特征网格不同是正常设计，不是丢一半IMU的录制错误。

记录时长59.350–145.250s，中位77.897s；定位帧569–1429。IMU平均199.969–200.0002Hz，LiDAR/定位约10Hz。此前原始抽查最大IMU/真值间隔0.020460367s、LiDAR0.105230569s；现有特征max_imu_age=0.02s比原录制验收更严格，受影响窗口直接跳过，不应改写原时间戳。

### 1.3 对齐、标签和泄漏

标签实际为 $y_k=R_{\rm est,k}^T(v_{\rm gt,k}^w-\hat v_k^w)$，单位m/s，**相加补偿**。世界真值先按manifest固定平移/旋转映射到camera_init。FAST-LIO的Odometry.twist在本工程实际是世界系速度，不能因child_frame_id再旋转一次；发布实现见 [laserMapping.cpp:664](../src/FAST_LIO/src/laserMapping.cpp#L664)，模拟真值见 [sensor_node.py:84](../data_collection/sensor_node.py#L84)。适配器 [ros_messages.py:13](../learning_compensation/data/ros_messages.py#L13) 已按这一真实约定处理。

8窗口标签的机体→世界往返误差仅5.55e-17m/s，符号、坐标系和单位一致。详细数学与历史各分量坐标见 [mathematical_formulation.md](mathematical_formulation.md)。原始残差是三维，只有weak后处理才限方向。

- [build_window](../learning_compensation/data/features.py#L37) 输入仅IMU、估计状态、在线几何；无真值、真实偏置、绝对时间、位置或场景ID。
- 相对旋转包含预测端点姿态；该端点已被观测，不是未来信息。真值插值使用未来真值只为离线标签，不进入网络。
- [Windows.fit_normalization](../learning_compensation/data/dataset.py#L75) 只拟合train，验证和测试复用；方差下限1e-8，std下限1e-4。长期重叠窗口被重复计入统计属于样本加权，不是跨集合泄漏。
- 当前120条全部group_id独立，清单校验整运动配置和各随机种子；同轨迹所有窗口继承原split。[plan.py:86](../data_collection/plan.py#L86)、[dataset.py:9](../learning_compensation/data/dataset.py#L9)。正式应使用make-split，不重新随机切窗口。
- 复用场景和速度档位是设计内的分层覆盖，不等于重复同一完整飞行记录。但运动参数间存在相关性，不能把约10万重叠窗口当作10万独立飞行样本。
- 历史90°已被反复查看，只保留历史对照；新测试中的90°是独立新配置，不是同一个原始bag。本次测试集统计用于健康检查，不据其挑模型或超参数。
- 当前训练数据的标签总体统计仅供审查：train标签均值 LABEL_MEAN m/s，标准差 LABEL_STD m/s；**本报告没有将它们写入模型或当正式归一化文件**。

### 1.4 少量异常的简单处置

原始关键文件无缺失、NaN/Inf或损坏。555个零字节文件是worker.log、可选lio调试输出、sensor.log或锁，不能据此删除轨迹。18条IMU和真值消息数不同的记录已经核对是启动阶段IMU延后≤0.105s，末端一致；因果历史覆盖规则会排除不足区段。

- smooth_train_027最后一个定位时间比真值末端晚**1ns**。已有prepare的真值覆盖判定自然跳过；不改标签、不补真值、不删整条。
- 10条光滑轨迹共207帧出现协方差微小负特征值；最差绝对−3.5459e-4，对同帧最大对角约4.8449e4，比例约−7.32e-9。状态/标签有限，协方差不进网络输入，保留原始数据并标记即可；以后若融合学习量，则必须另审协方差一致性。
- 16条轨迹有21个状态更新跃变，大多在恢复后增益=1时，属于需要评测的真实估计器行为，不是已证实录包损坏。保留并标记，不因跳变或位置误差大整条剔除。缺失/非有限/窗口陈旧则沿用现有跳窗。
- 77条原定位位置RMSE≥1m，是冻结定位器在该数据条件下的表现。不能为了好看只训练误差小的数据，也不能从“理想IMU”推断标签必为零；误差可由LiDAR更新/姿态/偏置耦合进入。当前审查不把每条米级误差都归因为同一已证实机制。
- 本次有效窗口的最大连续性检查：GAP_NOTE。评估器默认拒绝>0.3s间隔，不能跨缺口硬积分。

可直接保留120条原始记录，固定80/20/20不变；建议训练器仅使用现有规则通过的窗口，协方差/恢复跃变作为诊断标记。每条来源、窗口数及审查标志见 [trajectory_lists.json](validation_20261214_001/trajectory_lists.json)，这是可用轨迹清单，**不是训练器split.json**。无需补采。

## 2. 网络与数学实现

详见 [network_architecture.md](network_architecture.md) 和 [mathematical_formulation.md](mathematical_formulation.md)。关键代码是 [ConditionalDiffusion](../learning_compensation/models/diffusion.py#L12)，而不是FAST-LIO的geometry.hpp/filter.hpp；后两者属于冻结的几何检测/滤波处理。

完整区分：原始输入B×200×38 → GRU条件B×64；带噪扩散变量B×3；t编码B×16；拼接B×83；MLP预测**干净标准化速度残差**B×3；DDIM最终返回干净残差，再反归一化为m/s。总/可训练参数29,699，历史模型127,637字节。未发现维度错误。

损失仅 $\mathcal L=\mathbb E[\|\hat z_\star-z_\star\|_2^2/3]$，权重1；无epsilon预测MSE、位移、方向、连续性或按退化加权损失。AdamW默认权重衰减0.01。方向限制是推理后处理，不应画成训练方向约束损失。当前损失可以训练速度补偿基线，但不能保证时间积分后位置误差最小。

## 3. 补偿链路实际到哪里

[Predictor.predict](../learning_compensation/runtime/predictor.py#L20) 返回机体系物理残差。weak模式用在线可靠矩阵的补矩阵限制残差，可靠方向归零、恢复增益渐升时退出；无效几何不做全向补偿。具体见 [restrict_body_residual](../learning_compensation/runtime/direction.py#L31)。默认运行参数仍是raw，[ros_node.py:14](../learning_compensation/runtime/ros_node.py#L14)。

在线 [ros_node.py:88](../learning_compensation/runtime/ros_node.py#L88) 转回camera_init后发布**完整补偿速度**TwistStamped，修正模长超过2m/s拒绝，不是硬裁剪到2；新定位端点约10Hz，timer50Hz。无额外输出低通、多样本平均或自适应不确定性门控。恢复退场只在weak模式生效。

FAST-LIO2内部状态融合、协方差更新、伪测量噪声及交叉相关、在线补偿位置输出、EGO闭环均**尚未实现**。原定位器使用的几何增益与模型后处理不是同一条学习融合路径，不能混淆。当前数据实际参数guard_inertial_updates=false、consistent_planes=false；模型要绑定本次冻结基线，不能把后来候选策略写成已在本批启用。

离线位置等于原定位位置加速度残差的梯形积分，首个有效窗口积分修正=0、没有GT起点归零。若补偿平均有小偏差，整段位置可变差。历史90°数据原定位/原始扩散/弱方向扩散位置RMSE分别7.85/8.25/7.31cm，末端16.67/13.73/13.71cm。弱方向改善整段约6.9%，但7.95–19.35s中途变差；这一旧单轨迹结果不证明新120条上的泛化。

![历史误差曲线，非新训练结果](figures/historical_compensation.png)

## 4. 训练机制与最小验证

当前配置：batch64、30epochs、lr1e-3、AdamW、weight_decay0.01、clip1、seed7、推理seed17、GRU64、T100、DDIM10；默认CPU，历史smoke使用CUDA。每epoch按验证**三维速度RMSE**选best，测试独立执行。支持基本GPU和确定性实验，尚无AMP、学习率调度、early stopping、优化器断点续训或多GPU。完整参数表及84GB服务器建议见 [training_config.md](training_config.md)。不建议为占显存扩大网络。

验证产物位于独立目录 [validation_20261214_001](validation_20261214_001/)。测试代码 [minimal_function_check.py](tools/minimal_function_check.py) 没有optimizer.step、没有保存任何权重。

| 检查 | 实际结果 |
|---|---|
| 生产Windows加载器 | 读取旧真实train split；905训练窗口；batch 8×200×38，标签8×3 |
| 新120条真实训练样本 | smooth_train_001中8个分布于整条轨迹的窗口；同一真实build_window |
| 归一化 | 为功能夹具复用旧3条train数据fit出的统计；没有使用val/test统计，也不是正式80条norm |
| 显式正向扩散/去噪 | 8×3噪声变量，条件8×64，拼接8×83，输出8×3 |
| 生产loss函数 | LOSS_VALUE，有限；随机新模型，不能当精度结果 |
| backward | 所有参数梯度存在且有限；裁剪前总范数 GRAD_VALUE；clip1正常 |
| 完整DDIM | 10步全部执行，输出8×3有限 |
| 反归一化 | 有限；标准化往返误差5.55e-17 |
| 固定seed复现 | 相同batch最大差0；拆batch最大差7.45e-9（浮点容差） |
| 旧权重保护 | SHA256前后相同，21b2d51a68f1b03db92ac476e78d0f730ae018cc293dc967a7e71bb0f31e297b |
| 合同轻测 | 8项因果、坐标、方向恢复、轨迹隔离检查通过；未启动ROS |

详见 [minimal_check.json](validation_20261214_001/minimal_check.json)、[unit_tests.log](validation_20261214_001/unit_tests.log)。本次未进行短时过拟合或参数更新；一次有限梯度反传和已有smoke训练日志足以证明基本执行链路，不等于证明新批次精度。

## 5. 科研合理性与能力边界

| 问题 | 审查判断 |
|---|---|
| 为什么可以用扩散 | 不同IMU偏置、运动/几何历史可能导致条件残差不唯一；生成式条件模型可表达先验。这是合理动机，不是已证明优于回归。 |
| 退化信息是否真参与 | 是。可靠矩阵9维+valid+ratio进入每个时刻，经GRU进入MLP；还可在weak后处理直接限制方向。当前没有专门几何注意力或退化加权训练。 |
| 能否区分方向与程度 | 输入保留完整矩阵方向、增益、几何比值，具备信息；weak投影明确利用它们。网络是否学会充分利用，仍需留出轨迹及后续消融验证。 |
| 与普通GRU回归的理论区别 | GRU回归通常输出单一条件预测；扩散可表达多样候选与复杂分布。但本实现固定latent、x0-MSE训练，可能主要学条件均值，尚无优势实证。内部GRU只是条件编码器，本次不另跑GRU对照。 |
| 随机性是否被利用 | 当前主要用于训练加噪；推理固定seed且共享latent，没有利用多样性做选择或平均。 |
| 多次采样不确定性 | predict(seed=...)接口可生成不同候选；方差估计、校准、与滤波器融合的机制尚未实现。不能把单个输出当置信度。 |
| 是否可能记场景 | 有。场景种类4、独立训练轨迹80、运动以直线/yaw为主，重叠窗口高度相关；速度过程与退化长度部分相关。按轨迹隔离能防直接泄漏，不能消除场景先验偏差。 |
| 完全不可观测方向 | 模型利用已学运动/误差先验，不能凭空恢复任意真实速度、偏置或未见动作；不能替代缺失观测的物理信息，更不能保证长期不漂移。 |
| 论文贡献成熟度 | 可准确表述为“几何条件下的速度残差学习＋弱方向选择性补偿/恢复＋冻结定位器的独立轨迹评测”。尚不能声称新扩散架构、校准不确定性、滤波一致融合或已验证安全闭环。是否足以支持投稿还取决于正式测试中的持续位置RMSE改善和正常场景不受损。 |

## 6. 分级问题与最短下一步

**P0：无。** 没有发现必须先改算法、重采数据或重写标签才能训练的错误。

| 级别 | 具体事项 | 本次判断/建议 |
|---|---|---|
| P1 | 最优模型按速度RMSE选，不是整段位置RMSE | 保留基线先训；随后优先增加验证轨迹位置指标，不碰test挑epoch。 |
| P1 | 默认raw，weak需显式开启 | 后续弱方向效果报告必须标明模式，按相同输入对照；训练标签保留原三维残差。 |
| P1 | 120条派生窗口和固定训练split尚未生成 | 用已有export/prepare/make-split常规处理，不用旧smoke split代替、不重新随机分组。 |
| P1 | 恢复跃变/协方差微小PSD偏差 | 保留并标记；不把这些样本直接删掉。将来滤波融合前另审数值一致性。 |
| P1 | 场景/运动覆盖有限，ideal在新test中没有记录 | 现有受控噪声test仍可正式评估；论文明确范围，不能宣称测试覆盖所有档位。无需为第一版重采。 |
| P1 | 不支持优化器续训 | 使用独立结果目录和best保存即可完成此小网络基线；若需长任务再补续训。 |
| P2 | 不确定性/多采样、连续性、AMP/IO优化 | 当前均非训练门槛，后续逐项验证，避免同时堆叠改动。 |
| P2 | 影子输出到ESKF/EGO | 后续独立阶段，先处理时间、坐标、输入分布漂移、双重修正与协方差相关性。 |

最短路线：保留原始120条与既有权重→常规导出/切窗/固定split→训练集拟合norm→用当前架构正式训练→验证集选模型→独立测试报告整段位置和速度指标→最后再考虑滤波/导航闭环。本次在审查与功能验证处停止。
'''
replacements={'WIN_TABLE':win_table,'VALID_COUNT':str(summary['valid_windows']),'SKIP_COUNT':str(summary['skipped_windows']),'WINDOW_GIB':f"{summary['valid_windows']*200*38*4/2**30:.2f}",'SCENE_TABLE':scene_table,'NOISE_TABLE':noise_table,'LABEL_MEAN':str(np.round(mean,7).tolist()),'LABEL_STD':str(np.round(std,7).tolist()),'GAP_NOTE':('全部120条相邻有效端点最大间隔≤0.3s，现有连续积分评估可直接使用' if not gaps else '以下轨迹出现>0.3s有效窗口缺口：'+', '.join(gaps)+'；需在评估时显式分段，不能忽略缺口'),'LOSS_VALUE':f"{mini['production_loss']:.6f}",'GRAD_VALUE':f"{mini['gradient_norm_before_clip']:.6f}"}
for a,b in replacements.items():main=main.replace(a,b)
(OUT/'pretraining_audit.md').write_text(main)
print(json.dumps(summary,ensure_ascii=False)); print('Reports and figures saved.')
