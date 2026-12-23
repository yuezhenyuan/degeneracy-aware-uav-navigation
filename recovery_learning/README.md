# 物理引导的恢复漂移残差校正（独立离线模块）

不接入定位器或规划器，不改变扩散模型。`data.py`读取已有录包，`models.py`定义MLP和交叉注意力模型，`training.py`负责训练、验证和画图。原始数据只读；测试集只做目录及元数据盘点，不打开bag。

从工作区根目录执行（输出目录必须全新）：

```bash
cd ~/nav_ws
/usr/bin/python3 -m unittest recovery_learning.test_models -v
/usr/bin/python3 -m recovery_learning.data --dataset runs/collection_v1 --output runs/recovery_learning_NEW/data
/usr/bin/python3 -m recovery_learning.training --data runs/recovery_learning_NEW/data --output runs/recovery_learning_NEW/preflight --preflight --device cpu
/usr/bin/python3 -m recovery_learning.training --data runs/recovery_learning_NEW/data --output runs/recovery_learning_NEW/seed7 --device cuda --seed 7
```

正式初步对照默认至少需要20条训练轨迹事件、5条验证轨迹事件；不足时只做`--preflight`，不将小样本拟合当作效果证据。每条轨迹只取首个满足条件的事件；原来的80/20/20划分保持不变。六条闭环记录仅供开发诊断，因没有原始IMU，当前完整输入模型不能直接用于这些记录。

## 输入与符号

所有位置、速度、重力、弱方向均在估计器`camera_init`固定坐标系；IMU及偏置在传感器/机体坐标系，混合输入字段明确分开，不将IMU原始值假装为世界向量。姿态变化为估计器相邻历史采样的相对旋转向量。历史姿态审计字段是源码`SO3ToEuler`输出的近似角度，需除以57.3恢复弧度。

弱方向u由退化段方向外积的主特征向量确定，消除特征向量任意正负号。检测、触发、物理修正与输入均不读取真值。旧数据未记录弱状态枚举，依据原门控逻辑以有效几何下零方向增益识别退化，非零未满1为恢复。

历史H为L×39：gyro(3)、acc(3)、估计速度(3)、姿态变化(3)、bg(3)、ba(3)、g(3)、可靠矩阵(9)、特征值(3)、增益(3)、有效标志(1)、历史经过时间(1)、完整退化时长T(1)。历史采样约10Hz，截取末60秒至多600帧；T仍使用完整持续时间。每帧IMU只平均该时间之前100ms的原始采样。

恢复R为N×27：同一扫描v后验−预测(3)、p后验−预测(3)、特征值(3)、增益(3)、可靠矩阵(9)、有效标志(1)、恢复经过时间(1)、累计弱轴Δv(1)、累计弱轴Cp(1)、T(1)、c_phy(1)。上下文为[T,c_phy,u_x,u_y,u_z]共5维。R截止统一的恢复后第20帧，第一轮固定N=20；不使用触发之后的信息。

物理修正为`c_phy = .5*T*sum(u·(v_post-v_pre)) - sum(u·(p_post-p_pre))`。网络输出1维带符号米制残差，最终位置增量`u*(c_phy+c_net)`。标签为`u·(p_true-p_est)-c_phy`，真值由已有固定变换映射到估计坐标系，不拟合轨迹对齐。

A不校正；B物理；C物理+MLP；D物理+交叉注意力，B/C/D均在恢复后第20帧触发，完全相同。仅从触发时刻向后施加常量位置偏移，历史不重写，不修改滤波器状态或协方差，结果是离线位置修正而非导航成功率。

## 网络及训练

历史Linear(39,32)+LayerNorm+真实时间正弦编码→K/V；恢复Linear(27,32)+LayerNorm+时间编码→Q。2层交叉注意力，每层4头、残差LayerNorm及32→64→32 GELU前馈。屏蔽历史padding，恢复查询按有效帧均值池化，与Linear(5,32)上下文拼接，经64→32→1输出。恢复分支只含触发前缀，因此无需在该前缀内部额外使用因果掩码；不会输出更早时刻的在线预测。

MLP用相同H/R输入的有效均值和标准差及上下文，137→64→32→1。两者均用Huber(delta=1m)，目标不归一化；各输入仅使用训练事件拟合均值/标准差。AdamW lr=.001、weight_decay=.01、batch8、100epochs、clip1、seed7；按验证事件恢复后位置RMSE保存最佳权重，不使用测试集。少事件时不得把训练前向/反向验证误称为训练成功。

`configuration.json`、`split.json`、`normalization.json`、权重、逐轮日志、全部验证事件指标、比较图均保存在指定独立目录。过度校正定义为触发时弱轴误差过零且剩余幅度>1mm；同时报告RMSE，不能仅以过零判坏。

部署尚未实现：触发后位置跳变与滤波器协方差一致性、规划地图联动均不在本模块修改。
