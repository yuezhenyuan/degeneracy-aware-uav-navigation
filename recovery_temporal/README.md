# Physics-Constrained Temporal Reconstruction：离线实验

## 当前结果与运行环境

本轮已结束：新增300条恢复轨迹，最终240训练／60验证，原测试20条封存。最终成绩与逐轨迹证据见[阶段报告](../reports/decision_20261223/REPORT.md)。`best_model.pt`的导出规则不等于事后验证最好种子，请按报告核对模型身份。

远程学习环境实际使用Python 3.12、PyTorch 2.14.1+cu130；ROS仿真环境为Python 3.8／Noetic，两者分开。不要在ROS环境直接套用GPU环境或升级系统CUDA。依赖包括NumPy、SciPy、Matplotlib、PyTorch和用于离线读包的rosbags；本模块的GPU环境不适用旧`learning_compensation/requirements.txt`中的torch<2.5限制。已有服务器环境优先复用，本仓库尚未提供跨机器完整依赖锁文件。

`python -m recovery_temporal.data --help`、`python -m recovery_temporal.preflight --help`和`python -m recovery_temporal.scheduler --help`可查看参数；正式执行需要原始事件数据、对应目录结构及独立输出根目录。`scheduler`会启动真实训练，不是dry-run。历史部署路径仍在服务脚本中，换机器先核对参数与存储，不应直接复制旧后台启动命令。

本轮代码独立放在 `recovery_temporal/`。不改原Cross-Attention、扩散模型、FAST-LIO/EGO及在线飞控。原始测试20条不读取。

- `data.py`：每条原始bag只提取一次；复用实际退化检测/固定20扫描触发、IMU特征与时间对齐。新数据按定位器指纹分组。标签在因果特征固定后生成。
- `cache.py`：只用训练轨迹拟合归一化；10/15/20帧前缀同轨迹同集合；归一化、padding和目标一次缓存到GPU。
- `models.py`：保留物理+MLP/GRU/原Cross-Attention；新增历史Temporal Encoder、恢复Cross-Attention及速度序列回归头。模型forward采用输入白名单。
- `train.py`：可微实际dt积分、独立可关损失；FP32/BF16、断点续训、early stopping、梯度裁剪。每组独立输出。
- `evaluation.py`：A0–A6物理触发对照、固定20帧最优常量校正的离线下限；分阶段用累计估计替换。等待与触发后误差分别报告。
- `preflight.py`：真实数据梯度/积分闭合/前缀因果性/弱轴符号检查；实测batch、AMP及2/4/8进程吞吐。
- `scheduler.py`：从2并发开始，优先分配到当前无其他任务的GPU0/1，结合已测并发上限、GPU利用率、显存及外部任务调整。每分支有限搜索，低收益停止；有效候选5种子。总任务最多270，含复核；最长12小时（包含本轮预检时间），完成全部数据关键实验且饱和可提前结束。
- `report.py`：全部真实结果、逐轨迹、场景分类、复核均值/std、吞吐/GPU曲线及中文报告。
- `local_monitor.py` / `web.py`：60秒同步及本项目采集器有限重启；沿用原网页密码与隧道，仅只读。
- `reference_replay.py`：用户提供的 `/home/butterfly/下载/dard_replay.py` 的原样副本，用于交叉核对离线评分。

## 物理量与符号

世界系固定单位弱轴 `u` 由在线几何决定，不使用走廊朝向真值；特征向量符号先规范化。

预测的 `q_i` 是**传播区间平均速度残差**：

$$q_i=\frac{[(p_i^{gt}-p_{i-1}^{gt})-(p_i^- -p_{i-1}^+)]^Tu}{\Delta t_i}.$$

它不是单时刻后验速度误差。历史稀疏间隔中，传播项累加内部全部扫描；dt为真实时间差，单位秒。训练标签使用真值；推理不使用真值。

$$c_k=\hat c_0+\sum_H\hat q_i\Delta t_i+\sum_R\hat q_i\Delta t_i-C_{p,H}-C_{p,R}.$$

`c0`为历史窗口起点的后验位置修正，由独立小头预测；窗口最长60秒，窗口外历史无法被精确重建。`Cp`是同扫描后验减预测的位置修正之和，均来自定位器，显式扣除，避免重复补偿。

恢复分支还估计同扫描瞬时 `q_pre=v_gt-v_pre`、`q_post=v_gt-v_post`，利用确切恒等式 `q_post-q_pre+Δv=0` 做软约束；**Δv不是精确速度误差标签**。此项并不假设无人机没有主动加减速。

速度Huber和位置Huber分别按训练集速度/位置尺度归一化；默认权重1、1；恢复一致性0.1、平滑0.001（导数尺度0.1m/s²）；初始位置监督0.1独立保留。实际权重、尺度均写入每组配置。

B7在10/15/20帧各重新预测累计修正并替换旧值；10/15帧输入中的物理c_phy也重新计算，避免把第20帧信息泄漏给早期前缀。

## 本轮位置与查看命令

服务器结果：`/home/yunqi/DARD-Nav/recovery_temporal_20261221_001/`。

本地小型报告：`~/nav_ws/runs/recovery_temporal_20261221_001/remote_reports/`。

```bash
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'cat /home/yunqi/DARD-Nav/recovery_temporal_20261221_001/progress.json'
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'tail -f /home/yunqi/DARD-Nav/recovery_temporal_20261221_001/scheduler.log'
```

停止本轮GPU实验（不停止另一个计划内的数据采集）：

```bash
touch ~/nav_ws/runs/recovery_temporal_20261221_001/STOP
```

联网时60秒内转发到服务器；直接停止：

```bash
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'touch /home/yunqi/DARD-Nav/recovery_temporal_20261221_001/STOP'
```

断点续跑需明确延长预算后移除STOP并使用保存的 `start_scheduler.py`；不要直接运行第二个调度器，程序使用文件锁。断点保存模型、优化器、scheduler及随机数状态，恢复任务沿用同一attempt目录，失败重试使用新目录且旧日志保留。

原始bag归档继续由旧采集工具处理，只回收本轮产生且服务器SHA256校验通过的临时副本；历史文件、Windows文件系统均不作删除/强修复。
