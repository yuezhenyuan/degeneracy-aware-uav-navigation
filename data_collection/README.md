# 无人值守定位训练数据采集

独立入口为工作区根目录 `collect.sh`，不改变 `nav.sh` 或原有场景入口。只有 `run` 子命令会启动 ROS、运动、传感器和录包。`plan` 是无仿真的 dry-run，`status` 只读记录，`stop` 只向已核验身份的本工具进程请求停止。工具不调用大模型、云服务或训练程序，启动后不需要 Codex 监控。

**当前只完成代码、固定清单、dry-run 和轻量测试，尚未进行真实 ROS 采集。请先人工启动12条试采，验收后再跑正式批次。**

## 先复制这一条：查看试采计划

```bash
cd ~/nav_ws
./collect.sh plan --batch pilot --root runs/collection_v1 --all
```

不启动任何仿真。查看正式计划并另存完整参数报告：

```bash
./collect.sh plan --batch formal --root runs/collection_v1 \
  --report runs/collection_formal_plan_NEW.json --all
```

报告路径必须未使用。清单每条包含 run_id、split、场景、运动、噪声、独立种子、配置哈希和计划目录；同时打印数量、参数覆盖及磁盘预算。dry-run 不检查实际 ROS 启动时序，也不会建立 `collection_v1` 数据集。

## 固定规模与划分

| 场景 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| 光滑走廊 | 30 | 8 | 8 |
| 光滑段→立柱段 | 25 | 6 | 6 |
| 缓慢转动的混合场景 | 15 | 4 | 4 |
| 全程有柱 | 10 | 2 | 2 |
| 合计 | 80 | 20 | 20 |

`configs/manifest_120.json` 是完整、已采样并冻结的120条清单；`manifest_12.json` 是其中12条原样子集，四种场景各3条，每种含训练/验证/测试各1条。**试采12条计入正式120条，不是额外记录。** 使用相同数据根目录并在正式运行时加 `--resume`，可复用通过验收的试采记录。

`settings.json` 明确参数、单位、分配和依据；`SHA256SUMS.json` 锁定文件字节。生成器只用于显式开发新版本，拒绝覆盖已有清单；run/resume 不会调用生成器。不得编辑清单后继续旧数据集。需要改变运动、噪声或算法时，建立新版本和新输出根目录。

每条完整轨迹的物理运动和场景配置产生 group_id，排除噪声种子与仅用于描述的类别标签；同一运动的重复噪声版本不能跨 split。当前120条具有独立的运动配置，所有运动/偏置/测量噪声种子互不冲突。验证/测试包含30°/60°、22.5°/67.5°等训练角度之间的插值组合。90°也有新采样的运动，但**不使用反复查看的历史8m/20s记录，也不把它计入新测试集**。

## 运动、几何与噪声

- 使用现有 `corridor_sim.py` 的解析 LiDAR、侧墙/地面/顶面/柱子、机体系比力公式、yaw_profile 和 ImuErrorModel，不建立第二套雷达或噪声仿真系统。默认不生成/保存整张参考地图；可视化时才生成地图供原 RViz 使用。
- 新运动节点只扩展可控速度过程：平滑起步→匀速→平滑停车；分两次加速后匀速；分段减速再加速。每段速度用五次平滑多项式，位置由其解析积分、加速度由其解析导数生成，无瞬时速度跳变。“匀速”仅指主段，不从静止瞬间跳到目标速度。
- 三档峰值速度0.35/0.6/0.85 m/s，最大加速度0.1 m/s²；转动15–30°、16–24 s，正负方向均覆盖，峰值角速度不超过0.062 rad/s。历史8m/20s、32m/40s轨迹的峰值速度为0.75/1.5 m/s、最大加速度约0.1155 m/s²；历史30°/16s转动峰值约0.06136 rad/s。新运动幅度在这些运动学上限内，低速记录时间会更长，具体时序仍需试采验证。
- 这是与现有规定运动实验一致的**运动学传感器仿真**，不是动力学飞行或规划成功率实验。姿态只包含平缓 yaw；比力严格对应同一轨迹的加速度和姿态。
- 120m×6m×4m走廊沿用已有混合场景尺寸；雷达15m，IMU 200Hz、LiDAR 10Hz。运动28–38m，端墙全程在量程外；横向初值±0.35m、高度1.25–1.75m，按0.33m机体半径核对与墙、柱和顶底面的余量。
- 光滑场景用短/中/长行程范围28–30/31–34/35–38m结合速度改变退化持续时间。混合场景按8/14/20s目标弱段时间和速度过程布置立柱开始位置，考虑15m前视距离。柱子的4m离散间距、朝向和扫描几何会影响实际进入/退出时刻；**这些目标时间不作为退化标签，实际正常/退化/恢复只从在线几何审计统计**。全程有柱场景不声称存在退化段。
- 初始横向/高度只进入传感器生成和离线坐标变换，不传给 FAST-LIO 辅助定位。定位器只订阅原 IMU/LiDAR；启动时检查订阅图，拒绝向定位器接入真值、参考地图或含真实偏置的采集状态。

噪声均为受控扰动，未声称设备标定：

| 档位 | 加速度白噪声标准差 m/s²/样本 | 陀螺白噪声标准差 rad/s/样本 | 加速度偏置游走 m/s²/√s | 陀螺偏置游走 rad/s/√s |
|---|---:|---:|---:|---:|
| 理想 | 0 | 0 | 0 | 0 |
| 低 | 0.01 | 0.00025 | 0.0001 | 0.000005 |
| 当前 | 0.02 | 0.0005 | 0.0002 | 0.00001 |
| 高 | 0.04 | 0.001 | 0.0004 | 0.00002 |

当前档沿用现有 noisy_bias，高档仍低于已有 stress 档。120条中10条理想、31条低、40条当前、39条高。初始偏置每条每轴独立均匀采样幅值，并分层覆盖正负号；范围见 settings。偏置随机游走沿用 `bias += coefficient * sqrt(actual_dt) * N(0,1)`。白噪声是**单次采样标准差，不是噪声密度**，没有再乘/除 sqrt(200)。同种子重试保留相同配置与随机数序列，但墙钟调度导致时间戳和实际 dt 可略有不同；精确重放以原始 bag 为准。

## 实际采集命令：本次没有执行

已有 ROS Noetic 与工作区编译结果是前提；必要时先运行原 `./nav.sh build`。collect.sh 仅在 run 时 source ROS 和 devel，不安装依赖、不自动编译。

**启动12条试采：**

```bash
./collect.sh run --batch pilot --root runs/collection_v1
```

默认串行、无 GUI，使用独立本地 master 端口11591。目标端口或数据集锁占用时拒绝启动，其他端口上的用户 ROS 任务不受影响。可选 `--visualize` 使用原 RViz 视图，需要桌面；不录制画面。

**查看进度与验收：**

```bash
./collect.sh status --root runs/collection_v1
```

核对12条的 status、training_eligible、错误原因和 geometry_frames，检查混合场景确有退化与恢复；不要只看 completed 总数。定位失败但原始数据完整也计为采集完成，但不计为可训练。首次试采未通过时先排查日志，不应直接扩大到120条。

**人工确认试采通过后启动正式批次，复用试采：**

```bash
./collect.sh run --batch formal --root runs/collection_v1 --resume
```

**后台运行：**

```bash
mkdir -p runs
nohup ./collect.sh run --batch formal --root runs/collection_v1 --resume \
  > runs/collection_v1_console.log 2>&1 &
```

首次后台试采可把上面的 formal 改成 pilot，且新数据集不加 --resume。程序持续输出已完成/失败、run_id、耗时和目录；日志无需 Codex 读取。

**断点续跑：**

```bash
./collect.sh run --batch pilot --root runs/collection_v1 --resume
# 正式批次中断后则仍用 formal：
./collect.sh run --batch formal --root runs/collection_v1 --resume
```

续跑会核验完整清单、源码/二进制/算法参数，以及每条完成标记中 bag、manifest、验收和结果的哈希；仅有文件、未关闭 bag、配置不一致或缺验收都不能跳过。每条最多2次非人工中断的失败尝试，种子和参数不变，各 attempt 独立保存；失败耗尽后标记并继续其他轨迹。人工安全停止不消耗失败重试预算，续跑时另建 attempt，不接着写未完成 bag。源码/算法改变时拒绝复用，必须另建数据版本。

**安全停止：**

```bash
./collect.sh stop --root runs/collection_v1
```

前台也可 Ctrl+C。程序先停止本条数据源，关闭并等待录包，再清理自己的定位与 master 进程。进程按父子关系及 PID 创建时刻登记，涵盖 ROS 新建的子进程组；不使用全局 kill 命令。强制关机可能留下 `.bag.active`，恢复运行不会把它当成完成记录。

## 磁盘与初始化策略

启动前检查 ROS/Python 依赖、编译二进制、话题契约、端口、数据集锁和磁盘。默认预算按历史约74.6MiB/27s记录，保守取4MiB/s，加5GiB操作余量，并包含剩余任务、启动/超时余量及最大尝试次数。每条启动前再检查一次；预算不足则停止，不自动删数据。

估计不是硬件要求。可显式覆盖磁盘策略，例如在 run 命令后加 `--min-free-gib 3 --disk-rate-mib-s 4`。这两个操作策略单独记录，不改变固定运动/噪声/定位配置；不能用它们绕过配置一致性检查。计划报告打印单次和保守最坏情况预算，实际所需空间待试采后核对。

如果启动检查失败但已建立 dataset_lock.json，再次执行时加 --resume；不会因此假定已经采集完成。当前默认保守预算约为试采19.8GiB、正式154.4GiB，包含2次尝试及超时和空闲余量；不是预测一定会占用这么多空间。

每条启动独立 Python worker，避免 rospy 在多个 master 之间复用。先启动录包并等待订阅注册，再启动定位和静止传感器；达到5帧有效定位审计、数据新鲜且传感器/定位全部就绪后，才调用运动开始服务。初始化段、触发时刻和结束后5s静止段均保留。超时、进程退出、传感器中断都会落盘；定位中断后若原始传感器仍正常则继续完成轨迹，单独标记定位失败。

## 输出与后续训练接口

```text
runs/collection_v1/
  dataset_lock.json             # 算法二进制/源码与清单指纹
  manifest_120.json / manifest_12.json / settings.json
  source_snapshot/              # 采集代码与复用接口的单份快照
  active_runner.json / progress.json / current.json
  runs/<run_id>/attempt_001/
    spec.json / manifest.json   # 具体参数、split、标签坐标变换、实际传感器参数
    sensors.bag                 # 唯一原始组合记录
    runtime_parameters.json     # 现场 ROS 参数
    acceptance.json / result.json / execution.json
    complete.json               # 最后写入的可核验完成标记，损坏/未完成时不存在
    owned_processes.json / worker.log / 必要 ROS 与定位日志
```

实际录制的话题为原 `/sim/imu`、`/sim/lidar`、`/Odometry`、`/fast_lio/update_audit`、`/sim/ground_truth`，以及 `/collection/status`。审计包含估计位置/速度/姿态与惯性偏置、重力、世界可靠方向矩阵、弱方向、几何有效标志、方向增益；恢复由这些增益统计。真值包含位置、速度、姿态和角速度；状态话题还记录真实偏置轨迹的5Hz快照，仅供传感器核验，不供网络或定位器使用。

自动验收遍历 bag，检查关闭状态、时间戳、消息数量/间隔、关键字段有限性、位姿/审计同帧匹配、与真值的覆盖、运动执行和几何阶段计数。三类失败分开：`collection_damaged`、`motion_execution_failed`、`complete_localization_failed`。定位误差只作为离线报告，**不按误差大小拒绝数据**。异常区段以时间戳及原因保存，含无效几何；有未处理异常区段时 training_eligible 为 false，不自动混进训练集、不删除原包。几何阶段缺失也会有 coverage_warnings，不能拿计划区域充当退化标签。

后续采用现有 `./nav.sh learning export` 与 `prepare`，读取这些兼容 manifest 和 bag，沿用速度残差标签 `R_est.T @ (v_truth-v_est)`、初始位置偏移和因果窗口，不在采集时切窗口。**不要再用原随机 split 命令重新划分本批数据。** 处理完已验收轨迹后，通过固定划分导出器：

```bash
./collect.sh make-split --root runs/collection_v1 --batch formal \
  --prepared-root runs/collection_prepared_v1 --output runs/collection_v1/fixed_split.json
```

prepared-root 下按 run_id 存放既有 prepare 输出。导出器核验每条来源与验收、组别和 split 后生成现有训练器可读的 split.json，不读测试标签来选参数。存在尚未验收、定位缺失或未经审查的无效区段时拒绝导出；应先在独立后处理版本显式处理并保留原始证据，不能改完成标记绕过验收。

## 模块与本次验证边界

`plan.py` 管固定采样与校验，`motion.py` 管纯运动学，`sensor_node.py` 适配既有传感器，`worker.py` 管单条 ROS 采集，`processes.py` 管进程归属，`acceptance.py` 管离线验收，`runner.py` 管串行调度/断点续跑，`__main__.py` 管命令入口。

可执行轻量检查：

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s data_collection/tests -p 'test_*.py' -v
```

这些检查只使用数学函数、模拟 bag 接口、临时文件和短暂普通 Python 进程，不启动 ROS、仿真、真实录包或模型。真实 ROS 时序、机器负载下采样率与最终场景覆盖仍需用户的12条试采验证。完整导航过渡场景保留给以后闭环验证，不在这120条中。
