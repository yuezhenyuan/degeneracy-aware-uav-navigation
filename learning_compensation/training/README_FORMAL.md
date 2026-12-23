# 第一轮正式训练

独立入口：`python -m learning_compensation.training.formal`。原有train入口、网络、特征、速度残差标签、x0重建MSE和弱方向投影公式保持不变。

配置：`learning_compensation/configs/formal_round1.json`。100epochs、batch256、lr0.001、AdamW/weight_decay0.01、clip1、hidden64、T100、DDIM10、seed7、inference_seed17、FP32。无学习率调度、AMP或提前停止。

训练集80条66543窗口，验证20条16502，测试20条17073。训练期间测试文件只做划分/完整性核验，不加载测试样本做评估、归一化或选择权重。归一化只由现有Windows.fit_normalization在训练集拟合。

验证使用每条轨迹的整段有效窗口区间，约2秒历史预热没有补偿输出；baseline/raw/weak使用相同端点、相同原始定位起点。每条轨迹独立梯形积分，不以真值归零，不跨轨迹拼接，不跨>0.3秒缺口。三维位置/速度RMSE按端点平方误差汇总，另记录轨迹RMSE均值；末端误差是各轨迹末端三维误差范数的均值。

主方法weak：反归一化残差后，用已有在线几何矩阵限制弱方向；raw使用完全相同的网络预测而不限制方向。验证不增加新的滤波器状态更新或损失项，也不采用在线2m/s拒绝门限；属于已有离线补偿评估。

- best_velocity.pt：weak验证3D速度RMSE最低。
- best_position.pt：weak验证3D位置RMSE最低。
- last.pt：最近完整epoch的模型、优化器、Python/NumPy/Torch/CUDA/DataLoader随机状态和history。原子写入，断点最多重算一个未完成epoch。
- history.jsonl / validation_epochs/：每轮weak/raw/baseline指标、学习率、时间和显存。
- progress.json：当前epoch、batch、ETA、最佳模型。
- code_snapshot/、source_version.json、deployment_provenance.json：训练源码快照和来源。
- environment.json、requirements.lock、config.json、split.json、normalization.json：完整实验配置。
- 100轮结束自动生成training_curves.png、VALIDATION_SUMMARY.md、final_summary.json，以及两个最佳权重的验证轨迹结果。测试集不参与。

恢复必须使用相同配置、源码合同和split：

```bash
python -m learning_compensation.training.formal --split <fixed_split.json> \
  --config <相同配置> --output <原训练目录> --resume
```

SIGINT/SIGTERM会请求当前epoch完成后保存并退出。正式服务器通过`launch.py --resume`恢复，并拒绝在已有进程仍运行时重复启动。

监控：`python -m learning_compensation.training.dashboard --run <训练目录> --port 8765`，只监听127.0.0.1。页面每5秒读日志和nvidia-smi，无模型/API调用。客户端使用SSH本地端口转发访问。

GPU验证使用真实训练batch256，执行GRU、原损失、反向、裁剪、一次诊断优化器更新和完整DDIM。诊断模型不保存、不作为正式训练初值；正式训练重新按seed7初始化。GPU依赖只安装到项目虚拟环境，不修改系统CUDA或驱动。官方构建来源：https://pytorch.org/get-started/previous-versions/ 。
