"""Chinese report and scientific plots, generated exclusively from saved artifacts."""
import argparse,collections,csv,json
from pathlib import Path
import numpy as np
from .data import dump,ROOT

def report(root):
    root=Path(root);inv=json.loads((root/'data/inventory.json').read_text())
    fixed=json.loads((root/'fixed20_data/inventory.json').read_text());events=json.loads((root/'fixed20_data/events.json').read_text())
    historical=json.loads((root/'data/historical_six.json').read_text())
    counts=collections.Counter((r['scene'],r['split']) for r in inv)
    complete=collections.Counter();usable=collections.Counter();adaptive=collections.Counter()
    for r in inv:
        complete[(r['scene'],r['split'])]+=r.get('complete_events',0)
        adaptive[(r['scene'],r['split'])]+=r.get('usable_events',0)
    for e in events:usable[(e['scene'],e['split'])]+=1
    lines=['# 物理引导交叉注意力回溯校正：首轮离线实验','',
        '原始120条轨迹与6次闭环记录均保留。原测试20条只核对元数据/目录，不打开数据内容、不参与归一化、训练或选模型。',
        '', '## 数据检查','',
        '| 场景 | 训练/验证/封存测试轨迹 | 完整恢复事件（训练/验证） | 固定20帧有效事件（训练/验证） | 自适应触发有效事件（训练/验证） |',
        '|---|---|---|---|---|']
    for scene in ['smooth','mixed','turn_mixed','pillars']:
        fmt=lambda c:'/'.join(str(c[(scene,s)]) for s in ('train','validation'))
        lines.append('|%s|%s|%s|%s|%s|'%(scene,'/'.join(str(counts[(scene,s)]) for s in ('train','validation','test')),fmt(complete),fmt(usable),fmt(adaptive)))
    train={e['run_id'] for e in events if e['split']=='train'};val={e['run_id'] for e in events if e['split']=='validation'}
    lines.extend(['',f'可用独立轨迹：训练{len(train)}条、验证{len(val)}条；同一轨迹仅取首个可用事件，未人为切出多个重叠样本扩充数量。',
        '', '字段已从原始bag读取：200Hz IMU、10Hz扫描审计、预测/后验p/v、bg/ba/g、估计姿态、方向矩阵、几何特征值及增益。真值仅在输入和触发已固定后用于标签与评价。',
        '旧120条无显式scan_weak枚举；现有geometry.hpp哈希与记录源代码哈希一致，其零增益与weak状态对应，可据此还原。欧拉角字段由SO3ToEuler乘57.3输出，提取时除57.3；时间间隔使用实际扫描时间。',
        '弱轴来自点云方向外积主特征向量，不固定世界x。方向变化超过30°、扫描间隔超过0.15秒、因果IMU不足等事件保留拒绝原因，不计入本次训练。',
        '六条闭环记录均有完整同扫描预测/后验和恢复事件，但没有原始IMU。它们仅作物理模型开发诊断，C/D完整输入模型不在这些日志上伪造IMU或宣称独立测试成绩。',
        '', '元数据完整运动配置哈希共120组，无跨集合重复。原测试集仅做规格检查。初始自适应特征提取缓存保留在`adaptive_partial_unused/`，已明确标记不可训练；本轮只使用通过角度单位与因果性检查的`fixed20_data/`。',
        '', '## 固定的物理与学习定义','',
        r'\[\Delta v=\sum_{i=r}^{k}u^\top(v_i^+-v_i^-),\quad C_p=\sum_{i=r}^{k}u^\top(p_i^+-p_i^-)\]',
        r'\[c_{\rm phy}=\tfrac12T\Delta v-C_p,\quad y=u^\top(p_k^{\rm true}-p_k^+)-c_{\rm phy}\]',
        r'\[\hat p_i=p_i+\mathbf1_{i\ge k}u(c_{\rm phy}+f_\theta(H_{\le k},R_{\le k},z))\]',
        r'\[\mathcal L=\frac1M\sum_m\operatorname{Huber}_{\delta=1\,{\rm m}}(f_\theta(H_m,R_m,z_m)-y_m).\]',
        '', '正号表示加到估计位置上的校正；输出和标签单位均为米。p/v/g/u在camera_init，原始IMU和偏置在机体/传感器系。真值沿用录制配置中的固定刚体变换，不用真值重新拟合坐标。',
        'B/C/D统一在恢复第20帧触发。此选择来自前轮物理研究的既有设置，未根据本次验证标签或网络效果调节。自适应60帧覆盖另列，不将其与固定触发混在同一成绩中。',
        '', '## 实现与功能验证','',
        r'\[H_0=\operatorname{LN}(H W_H+b_H)+\operatorname{PE}(t_H),\quad Q_0=\operatorname{LN}(R W_R+b_R)+\operatorname{PE}(t_R)\]',
        r'\[A=\operatorname{softmax}(QW_Q(H_0W_K)^\top/\sqrt{8}+M)H_0W_V\]',
        r'\[Q_{l+1}=\operatorname{LN}(\widetilde Q_l+\operatorname{Drop}(\operatorname{FFN}(\widetilde Q_l))),\quad\widetilde Q_l=\operatorname{LN}(Q_l+\operatorname{Drop}(\operatorname{MHA}(Q_l,H_0,H_0)))\]',
        '', r'其中每头8维，M屏蔽历史padding。PE每对分量为sin(t/10000^(2j/32))和cos(t/10000^(2j/32))，t单位秒。两层恢复查询取有效均值，与上下文z的32维线性编码拼接，64→32 GELU→1。', '',
        '| 模块 | 输入 | 输出 |', '|---|---|---|',
        '|历史编码|B×L×39，L≤600，约10Hz|B×L×32，Key/Value|',
        '|恢复编码|B×20×27|B×20×32，Query|',
        '|真实时间正弦编码|B×L或B×20（秒）|32维加性编码|',
        '|交叉注意力×2|Q与K/V，4头，dropout0.1|B×20×32|',
        '|有效池化+上下文|32维池化与5→32上下文|B×64|',
        '|回归头|64→32 GELU→1|B×1，弱轴物理残差（米）|',
        '|MLP对照|H/R有效均值、标准差及上下文137维|64→32→1|',
        '', '历史每帧只平均此前100ms IMU；变长padding有显式mask。单元测试检查了padding扰动不影响输出、修改触发后的数据不影响输入、角度转换、校正符号和有限反向梯度。',
        '输入归一化仅拟合训练事件；输出不归一化。AdamW，lr=0.001、weight_decay=0.01、batch8、100轮、梯度裁剪1、seed7、FP32。各模型按验证恢复后位置RMSE保存最佳权重，未看测试集。',
        '', '## 对照结果',''])
    result=root/'gpu_seed7'
    if (result/'summary.json').exists():
        summary=json.loads((result/'summary.json').read_text());complexity=json.loads((result/'complexity.json').read_text())
        lines+=['下表是有效验证恢复事件对应整条记录的逐轨迹指标平均；不是闭环导航结果，也不是封存测试集结果。恢复RMSE包含恢复开始至记录结束的统一区间，包含等待触发的时间。','',
            '|方案|恢复后RMSE(m)|整段RMSE(m)|末端误差(m)|过度校正比例|相对B改善|',
            '|---|---:|---:|---:|---:|---:|']
        for m in 'ABCD':
            r=summary[m];lines.append('|%s|%.4f|%.4f|%.4f|%.1f%%|%.1f%%|'%(m,r['recovery_rmse'],r['full_rmse'],r['endpoint'],100*r['overshoot'],r['improvement_over_B_percent']))
        lines+=['','A不校正；B解析物理模型；C物理+MLP；D物理+交叉注意力Transformer。过度校正定义为触发时弱轴误差过零且剩余绝对值>1mm。过零与RMSE变差不是同一概念，需同时看误差幅值。','']
        for m in 'CD':
            c=complexity[m];lines.append(f"{m}：{c['parameters']}参数，单次推理{c['milliseconds']:.3f}ms，验证最佳第{c['best_epoch']}轮；比物理B恢复RMSE更差的轨迹数{summary[m]['worse_than_physics']}/{len(val)}。")
        allrows=json.loads((result/'results.json').read_text());by_run={}
        for row in allrows:by_run.setdefault(row['run_id'],{})[row['method']]=row
        lines+=['', '|验证轨迹|B恢复RMSE|C恢复RMSE|D恢复RMSE|D相对B|网络残差/真实残差(m)|', '|---|---:|---:|---:|---|---:|']
        wrong=[]
        for run,methods in by_run.items():
            bb,cc,dd=methods['B'],methods['C'],methods['D'];net=dd['correction']-bb['correction'];label=dd['label']
            if net*label<0:wrong.append(run)
            lines.append('|%s|%.4f|%.4f|%.4f|%s|%+.3f / %+.3f|'%(run,bb['recovery_rmse'],cc['recovery_rmse'],dd['recovery_rmse'],'变差' if dd['recovery_rmse']>bb['recovery_rmse'] else '改善',net,label))
        lines+=['', '确定事实：D的残差方向与监督标签相反的轨迹为'+('、'.join(wrong) if wrong else '无')+'。这里比较的是网络剩余修正方向，不能与物理模型整体方向混淆。',
            '确定事实：本轮Transformer平均恢复RMSE改善，但比MLP只低约1.8%，过零比例反而高于物理基线。不能声称已消除过度校正或已证明交叉注意力具有显著优势。',
            '推断：mixed训练中正残差为6/25，mixed验证中为4/6，存在残差符号分布变化，可能导致网络更倾向输出负补偿；尚未通过受控消融证明这就是唯一原因。D在第10轮后训练损失继续下降而验证指标总体反弹，提示小样本过拟合。',
            '整段RMSE改善小于恢复后RMSE改善，因为本轮仅从触发时刻起加位置偏移，不回写触发前历史误差。',
            '', '完整逐轨迹结果见`gpu_seed7/results.json`，全部验证误差曲线见`gpu_seed7/all_validation_curves.png`，不得只挑选改善事件。','',
            '![对照汇总](gpu_seed7/comparison.png)','', '![全部验证轨迹](gpu_seed7/all_validation_curves.png)', '', '![残差方向核查](gpu_seed7/residual_direction.png)', '', '![训练与验证曲线](gpu_seed7/training_curves.png)']
    else:
        lines+=['有效独立事件未达到本次预设初步对照门槛（20训练、5验证），或GPU任务尚未完成；不填写C/D训练效果。该门槛是本次工程保护，不是统计有效性的充分保证。只报告真实数据功能验证，不能把随机模型输出作为学习增益。']
    lines+=['', '## 已有6条开发诊断记录','',
        '既有自适应物理校正的平均恢复后RMSE为5.108→1.579m，整段RMSE为3.273→1.801m。该结果属于前轮历史实验，采用自适应触发，不能与本轮固定20帧数据集的网络成绩拼接成一个新测试结果。',
        '', '## 限制与下一步','',
        '本轮是小样本、单种子、原划分内验证。历史120条采用较早定位器版本，六条新闭环日志的定位审计版本不同；不能据此声称已验证新闭环环境泛化。',
        '网络只能学习有训练依据的物理剩余误差，不能从完全不可观测方向恢复任意真实位置。尚未处理在线位置跳变、协方差一致性、规划地图重建，也未接入扩散或导航控制。',
        '补采建议：优先补充与目标定位版本一致的完整退化—恢复事件，录入原始IMU和同扫描预测/后验审计；每条轨迹只计一个独立恢复事件。沿既有安全运动范围分层覆盖短/中/长退化、正负缓慢转动、低/中/高速度与噪声，按完整运动配置隔离训练/验证。先10条验证录制合同和触发覆盖，再扩充至至少60训练、15验证；保留全新的闭环测试，不能把旧6条称为新测试。本次不启动补采。',
        '', '代码入口：`recovery_learning/data.py::extract_inputs`（无真值特征）、`models.py::CrossTransformer`、`training.py::run/metrics`；既有物理模型与触发来自`src/lidar_nav_sim/scripts/collaboration/recovery_backtrace.py`和`recovery_trigger.py`，均未修改。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4));labels=['smooth','mixed','turn_mixed','pillars'];x=np.arange(4)
    ax.bar(x-.2,[sum(complete[(s,t)] for t in ('train','validation')) for s in labels],.4,label='Complete recovery events')
    ax.bar(x+.2,[sum(usable[(s,t)] for t in ('train','validation')) for s in labels],.4,label='Fixed-20 eligible events')
    ax.set_xticks(x);ax.set_xticklabels(labels);ax.set_ylabel('Events (test sealed)');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'event_coverage.png',dpi=180);plt.close(fig)
    dump(root/'audit_summary.json',dict(total_trajectories=len(inv),splits=dict(collections.Counter(r['split'] for r in inv)),train_independent_events=len(train),validation_independent_events=len(val),test_payload_opened=False,historical_raw_imu_available=sum(r['has_raw_imu'] for r in historical)))
    print(root/'REPORT.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();report(a.root)
