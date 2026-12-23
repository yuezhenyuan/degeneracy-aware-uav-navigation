# 速度残差学习补偿

本模块独立于 FAST-LIO。固定定位算法，使用近期 IMU、估计状态与几何退化信息，预测三维速度残差。当前直接训练条件扩散模型，不进行独立 GRU 对照；原 GRU 回归源码保留。扩散模型内部的 GRU 仅用于编码输入历史。原定位源码、已有仿真场景和历史 runs 均保持。

## 目录与职责

| 目录/文件 | 职责 |
|---|---|
| `configs/` | 传感话题、坐标系、算法冻结条件、训练参数、轨迹元数据模板 |
| `data/recording.py` | 源码/二进制/配置指纹、现场参数核验、rosbag 录制 |
| `data/replay.py` | 历史传感器 bag 在当前冻结算法上重放、输入完整性核验、生成组合 bag |
| `data/ros_messages.py` | ROS 消息到数值状态的统一适配 |
| `data/features.py` | 离线与在线共用的因果窗口与坐标转换 |
| `data/prepare.py` | bag 转换、真值对齐与离线标签生成 |
| `data/split.py`、`dataset.py` | 整轨迹分组、数据完整性检查、训练集归一化、内存映射读取 |
| `models/gru.py` | GRU 直接回归速度残差 |
| `models/diffusion.py` | GRU 条件编码 + 小型 MLP 去噪器；DDPM 训练、DDIM 推理 |
| `training/train.py` | 训练、梯度约束、验证集选择检查点 |
| `evaluation/evaluate.py` | 未见轨迹的速度/位置对比表与误差图 |
| `runtime/predictor.py`、`ros_node.py` | 权重加载、推理、独立 ROS 速度输出 |
| `tests/` | 因果性、坐标系、积分间隙、模型接口检查，待执行 |

所有命令由 `__main__.py` 统一调度，模块按需导入。无需改 catkin 配置，也不把 PyTorch 加入现有定位节点。

## 数据约定

- IMU 为 **IMU/body 坐标**的角速度 rad/s、比力 m/s²，名义原始频率沿用当前 200 Hz；按时间戳读取。
- 估计状态来自 `/Odometry` 与**完全相同扫描时间戳**的 `/fast_lio/update_audit`，不使用控制器预测话题 `/lio/odom` 混入扫描后验。
- 现有 FAST-LIO 和仿真器的线速度实际采用各自世界坐标表达，尽管 Odometry 的 child_frame_id 为机体。适配器遵循现有代码，不按通用 ROS 约定再次旋转线速度。
- 统一世界坐标为 FAST-LIO `camera_init`；真值到该坐标的刚性变换必须显式配置。走廊默认平移 `[0,0,-1.5]`，过渡场景为 `[-2,0,-1.2]`。初始朝向变化时须核对旋转，不能用真值逐帧对齐估计结果。
- 每个窗口为 200 个、100 Hz 的样本，首尾跨度 1.99 s。IMU 和估计状态均采用**过去样本保持**；缺历史、缺帧、超龄则丢弃窗口，不从未来插值输入。
- 38 维输入：角速度3、比力3、机体系估计速度3、相对窗口末端姿态矩阵9、陀螺偏置估计3、加速度偏置估计3、机体系重力估计3、机体系几何投影矩阵9、几何有效标记1、几何比值1。
- 使用完整投影矩阵表达方向，避免弱方向特征向量正负翻转。无效几何由显式标记告知模型。
- 标签为 `R_est.T @ (v_truth_in_est_world - v_est_world)`，单位 m/s；推理后用当前估计姿态转回世界坐标。
- 绝对位置、真值、真实偏置、轨迹编号、区域坐标和已知走廊轴向不进入网络。`evaluation_axis_world` 仅作离线轴向指标，单位向量在仿真世界坐标表达。

`manifest.json` 分别保存声明的轨迹/传感器条件、实际传感器参数、滤波器配置、运行 ROS 参数、代码和二进制指纹、bag 哈希。完整 IMU/真值/估计流写入 `streams.npz`，逐帧完整审计信息保存在 `audit.jsonl`。当前接口不新增真实偏置轨迹发布；慢漂移参数和随机种子可追溯，但不应把初始偏置当成逐时刻真实偏置。

预处理后：大窗口写 `x.npy` 供内存映射，标签/时间/离线指标写 `windows.npz`，来源和特征定义写 `manifest.json`。输出建议全部放 `runs/learning_*/`，Git 已忽略。

## 执行步骤

从工作区根目录使用 `./nav.sh learning ...`。离线数据处理需要 NumPy/SciPy；模型训练需要 PyTorch，依赖范围见 `requirements.txt`。ROS 录制、bag 导出和在线节点需先 source ROS 环境。代码不会自动安装依赖。

### 1. 固定定位版本与录制

先编译确认二进制对应目标源码，再冻结。不改变现有定位算法和滤波参数：

```bash
cd ~/nav_ws
./nav.sh learning freeze --workspace . \
  --config learning_compensation/configs/corridor.json \
  --output runs/learning_v1/estimator_lock.json
```

`freeze` 仅写指纹，不启动场景，也不代替编译。请保留 Git 基线标签与实际源码哈希；源码指纹锁定四个核心文件、IMU 传播、预处理及配置，二进制哈希锁定构建结果。

`corridor.json` 对应现有自动几何门控：`adaptive_gate:=true reliable_updates:=false imu_init_seconds:=2`，所有理想/带噪条件统一使用 2 s 初始化。`transition.json` 对应现有过渡场景自动版，算法参数相同。若 ROS 中残留其他参数导致核验失败，先检查实际启动配置。

场景由现有入口另行启动，录制器只录制，**不发送目标、不自动改变轨迹或参数**。录制必须从运动开始前覆盖到恢复段结束。复制并编辑 `trajectory.example.json`，填写实际轨迹、速度、退化长度、传感器 profile 和 seed，不能把模板值当成测量结果：

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
./nav.sh learning record --workspace . \
  --config learning_compensation/configs/corridor.json \
  --lock runs/learning_v1/estimator_lock.json \
  --metadata /path/to/trajectory.json \
  --output runs/learning_v1/raw/trajectory_001 --seconds 90
```

录制 topics 包含实际带扰动 IMU、LiDAR、扫描后验、退化审计和真值；真值只供离线处理。实际传感器 profile/seed 与声明不符时拒绝录制。传感器噪声仍沿用原仿真实现的每样本标准差和按 `sqrt(dt)` 离散的偏置游走，属于受控合成扰动。

本模块尚不提供自动轨迹生成或条件遍历。后续按已有计划采集：轨迹变化、速度、退化长度、理想/正偏置/负偏置/带噪慢漂移、多随机种子；每条完整轨迹只录制一次。

### 2. 转换、构造窗口、整轨迹划分

```bash
./nav.sh learning export --recording runs/learning_v1/raw/trajectory_001 \
  --output runs/learning_v1/streams/trajectory_001
./nav.sh learning prepare --trajectory runs/learning_v1/streams/trajectory_001 \
  --output runs/learning_v1/prepared/trajectory_001
# 为各条轨迹重复转换后再划分，至少三个不同 group_id。
./nav.sh learning split --root runs/learning_v1/prepared \
  --output runs/learning_v1/split.json --seed 7
```

每条轨迹独立生成窗口，窗口不会跨轨迹边界。划分只分配整条轨迹，不随机分窗口。同一路线/条件的重复录制应共用 `group_id`，一起进入同一集合。按组约 70/15/15 划分，小数据集取整后比例会变化。需要专门留出未见条件时加 `--held-out-groups group_a group_b`，这些组全部进入测试集，其余组只分训练/验证。

训练前重新检查轨迹/组交叉、文件哈希、特征约定和定位算法指纹；只从训练集估计归一化参数。准备窗口早于划分不会拟合全局统计，也不混合不同轨迹。缺帧窗口数量被记录；不应通过放宽时间容差掩盖录制问题。

### 3. 训练条件扩散模型

```bash
./nav.sh learning train --split runs/learning_v1/split.json \
  --config learning_compensation/configs/diffusion.json --output runs/learning_v1/diffusion_seed7
```

默认 CPU、条件编码器隐层 64；扩散训练 100 步，DDIM 推理 10 步。去噪器直接预测标准化的干净速度残差（x0），避免末端接近零信号幅值放大误差。扩散采用固定噪声种子的单样本推理，输出不依赖评估分批；当前不提供不确定性估计。训练记录参数、软件版本、划分哈希和验证集速度 RMSE，以该指标选择 `best.pt`。测试集不参与选模型。多个训练种子需分别修改配置并写入不同目录。

### 4. 未见轨迹离线评估

```bash
./nav.sh learning evaluate --split runs/learning_v1/split.json \
  --checkpoint runs/learning_v1/diffusion_seed7/best.pt \
  --output runs/learning_v1/eval_diffusion
```

生成 `comparison.csv`、`report.json`、每条测试轨迹的预测数组和误差图，包括轴向/三维位置 RMSE、末端误差、速度误差、正常/退化/恢复后 1 s 的指标和推理耗时。正常/退化由几何投影增益判断，不按场景坐标判断。

补偿位置定义为 **原估计位置 + 补偿速度残差的梯形积分**，保持原始位置修正；从首个有效窗口的原估计位置开始，不用真值重新初始化。不将补偿速度从零重新积分冒充滤波效果。报告明确列出实际评估起止时间，约 2 s 热身段不在评估内。连续窗口之间若间隔超过 0.3 s，停止位置评估，避免跨缺帧积分。

表中各阶段的末端误差指该阶段最后一个评估时刻；只有 all 的末端误差代表本次有效轨迹终点。耗时为预热后分批推理的平均值，包含输入归一化和设备拷贝，不代表 ROS 闭环延迟。

### 5. 独立在线速度接口

```bash
./nav.sh learning online --workspace . \
  --config learning_compensation/configs/corridor.json \
  --checkpoint runs/learning_v1/diffusion_seed7/best.pt
```

仅订阅 IMU、原始扫描后验和退化审计；不订阅真值。核验源码、二进制、窗口和实际 ROS 参数后，在 `/learning_compensation/velocity` 发布世界坐标的 `TwistStamped`，时间戳为扫描时刻，角速度字段未提供。`/learning_compensation/inference_status` 发布特征构造和推理耗时。历史不足、输入超时、时间倒退或残差超过配置上限时不输出。

该接口尚未连接规划器/控制器，不发布补偿位置、不写 TF、不替换 `/lio/odom` 或 `/cloud_registered`。导航接入需要后续统一处理位姿、速度和点云注册的一致性，并验证成功率、碰撞及完整延迟。当前不能声称已实现学习补偿闭环或任何性能改善。

## 小规模端到端跑通入口

已有历史传感器目录需包含五个子目录：`smooth_0`、`smooth_90`、`mixed_45`、`pillars_0`、`turn_mixed_45`，每个有 `smooth.bag` 与原仿真 `metadata.json`（完整 IMU 参数、轨迹参数）。历史数据不随源码上传。

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
./nav.sh learning smoke --workspace . \
  --sensor-root runs/degeneracy_causal_001/noise/noisy_bias/7 \
  --output runs/learning_diffusion_smoke_NEW --epochs 30 --device cuda
```

无 GPU 时使用 `--device cpu`。入口先检查并冻结当前算法，用独立 ROS master 依次重放传感器 bag，核验完整 IMU/LiDAR 消息哈希和末帧处理，生成新的组合 bag，再执行转换、窗口生成、整轨迹分组、扩散训练和测试评估。测试组固定为 `smooth_90`，验证组按 seed 7 从剩余组选择。只运行扩散，不启动 RViz、飞行或规划。

默认输出目录必须新建，历史数据只读。若训练失败，日志与已完成数据保留。可在同一命令后添加 `--resume`，核验算法指纹及数据哈希后复用已完成的数据，训练写入新的尝试目录，失败目录不覆盖。`completion.json` 记录实际成功的检查点和评估路径；不要固定假定是 `diffusion/best.pt`。五条轨迹、单传感器种子仅用于验证链路，不能用来宣称跨条件鲁棒性。

首次跑通结果见 [验证报告](../docs/LEARNING_DIFFUSION_SMOKE.md)：已完成30轮扩散训练；末端误差改善，但整段三维位置和速度 RMSE 回退，尚不能认定补偿有效。当前尚未连接导航闭环。

## 第一阶段：输出方向限制（不重训）

原始模型虽然输入了几何方向信息，输出并没有硬性方向限制。新增 [runtime/direction.py](runtime/direction.py) 在速度残差反归一化后，使用扫描端点的在线几何矩阵限制输出：

`delta_v_world = R_est @ (I - P_body) @ delta_v_body`。

`P_body = R_est.T @ P_world @ R_est` 是 FAST-LIO 的可靠更新矩阵，不能直接把 P 当成弱方向矩阵。方向增益为0时保留补偿，为1时去掉补偿；恢复时沿用已有的滞回与0.2步长增益，补偿权重随之逐步降到0。无效几何直接停止补偿。此逻辑只读取当前估计与几何特征，不读取真值或场景位置。

原始推理与训练代码、权重均保留，原 `evaluate` 命令不变。新对比入口：

```bash
./nav.sh learning direction-audit \
  --split runs/learning_diffusion_smoke_001/split.json \
  --checkpoint runs/learning_diffusion_smoke_001/diffusion_002/best.pt \
  --baseline-evaluation runs/learning_diffusion_smoke_001/evaluation_002 \
  --output runs/learning_direction_NEW --device cuda --include-diagnostics
```

测试集分别比较无补偿、原始扩散、方向限制扩散；`--include-diagnostics` 额外报告训练/验证轨迹，明确标为诊断，不作独立测试。弱方向位置 RMSE 使用在线几何检测的弱子空间，不使用已知走廊轴向，并只在有效弱帧计分；不以恢复中的软增益缩小误差指标。

ROS 独立输出可用 `online ... --compensation-mode weak` 启用相同的限制函数；默认 `raw` 保持原始行为。当前只验证离线计算和相关单元测试，尚未执行该 ROS 模式，也未接入滤波器或导航。补偿速度归零后，已经积分的位移修正保留，不重置位置、不跳回原轨迹。

第一阶段结果与改善/回退时段见 [报告](../docs/LEARNING_DIRECTION_STAGE1.md)。当前暂停在第一阶段，没有增加位移损失、重训或扩充数据。

## 代码检查命令

```bash
python3 -m unittest discover -s learning_compensation/tests -p 'test_*.py'
```

合约测试覆盖因果窗口、坐标变换、积分间隙、轨迹分组及模型接口。端到端结果应以具体输出目录的日志、检查点和评估表为依据。
