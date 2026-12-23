# DARD-Nav：退化感知无人机导航与恢复漂移校正

基于 **ROS Noetic、FAST-LIO、EGO-Planner、SO3 控制器及四旋翼动力学**的激光雷达导航研究工作区。研究重点是几何退化检测、方向选择性测量更新、恢复，以及错误定位对闭环导航的影响。

定位基线为 `localization-baseline-v1`：**源码基线与可复现实验入口，不代表退化导航已经可靠**。目前包含扩散速度补偿、恢复阶段物理回溯、MLP／GRU／交叉注意力残差学习和时序速度误差重建，均保留历史实现及结果。学习校正目前只做离线验证，尚未接入定位滤波器或导航闭环。

**最新总结（2026-12-23）**：[阶段报告与下一步建议](reports/decision_20261223/REPORT.md)。新增300条恢复轨迹最终按240训练／60验证使用，原20条测试继续封存。相同60条验证上的恢复RMSE：物理模型1.074米，物理＋GRU五种子均值0.767±0.012米，原交叉注意力0.803米，时序Transformer＋约束1.165米；新Transformer尚未优于GRU。这些是离线验证结果，不能作为避障安全证明。完整逐轨迹结果、不同数据批次和局限见报告，不能混用旧批次数字。

扩散模块见[学习补偿说明](learning_compensation/README.md)；其早期小规模结果保留在[历史报告](docs/LEARNING_DIFFUSION_SMOKE.md)，不代表最新恢复学习结果。

## 当前模块与离线入口

| 目录 | 用途 | 使用说明 |
|---|---|---|
| `src/`、`nav.sh` | ROS定位、规划、控制、动力学与场景 | 下文编译／启动；保留第三方源码和许可 |
| `data_collection/`、`collect.sh` | 固定120条及12条试采、验收与续采 | [采集说明](data_collection/README.md) |
| `collection_dashboard/` | 采集进度只读页面 | [页面说明](collection_dashboard/README.md) |
| `learning_compensation/` | 条件扩散速度补偿、位移／推理监督对照 | [模块说明](learning_compensation/README.md) |
| `recovery_learning/` | 恢复事件提取及原MLP／交叉注意力 | [离线说明](recovery_learning/README.md) |
| `recovery_overnight/` | 原恢复模型、扩展采集和历史搜索实现 | [历史协议](recovery_overnight/README.md)；legacy搜索已停，不推荐重启 |
| `recovery_temporal/` | 时序重建、缓存、有限调度及评价 | [实现和数学定义](recovery_temporal/README.md) |
| `reports/` | 数据审查、训练和失败分析、结果证据 | [当前决策报告](reports/decision_20261223/REPORT.md) |

不启动仿真的计划与测试命令：

```bash
./collect.sh plan --batch pilot
./collect.sh plan --batch formal
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest data_collection.tests.test_collection
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest recovery_learning.test_models
```

原始数据、模型权重、虚拟环境、录包和实验运行目录不上传Git。克隆源码不能直接重放缺少的历史数据；先按对应模块说明准备已有数据或单独采集。ROS侧环境与远程学习环境分离；学习依赖见各模块说明。历史服务器脚本可能含机器专用路径，运行前应检查CLI参数和输出目录，勿直接重启旧后台任务。

## 环境与依赖

已验证环境：Ubuntu 20.04、ROS Noetic、Python 3.8、GCC 9、CMake、Eigen3、PCL、OpenCV。默认通过 `/opt/ros/noetic/setup.bash` 加载 ROS。RViz 和自动窗口截图需要可访问的 X11 桌面；无桌面时使用 `rviz:=false open_images:=false`。

先按 ROS 官方说明安装 Noetic desktop 及 rosdep，然后安装构建、数值计算和图形依赖：

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git libeigen3-dev libpcl-dev \
  libopencv-dev libboost-all-dev libpugixml-dev libarmadillo-dev \
  python3-rosdep python3-numpy python3-scipy python3-matplotlib \
  python3-yaml python3-pyqt5 x11-utils libxtst6
```

**Livox-SDK 是外部系统依赖**：当前机器已有 `/usr/local/lib/liblivox_sdk_static.a`。新机器请按 [Livox-SDK 官方说明](https://github.com/Livox-SDK/Livox-SDK)在工作区外编译安装兼容的 SDK，并记录所用版本。驱动的 CMake 会查找该库；未找到时，上游脚本可能尝试联网下载 SDK。该外部 SDK 的历史安装提交尚未追溯，不应将本仓库称为已经锁定全部系统依赖的容器环境。

## 获取、编译与检查

```bash
git clone https://github.com/yuezhenyuan/degeneracy-aware-uav-navigation.git ~/nav_ws
cd ~/nav_ws
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src -r -y
./nav.sh build
./nav.sh test
/usr/bin/python3 src/lidar_nav_sim/tests/test_transition_geometry.py
```

第三方代码都是**普通源码目录**，包含本地修改和 ikd-Tree；不需要执行 `git submodule update`。`src/CMakeLists.txt` 保留 Noetic 标准 catkin 顶层链接，需先安装 Noetic。

`nav.sh build` 使用 Release、Python `/usr/bin/python3`、最多 4 个并行任务。内存不足时可直接用 `catkin_make -C "$PWD" -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j2 -l2`。

## 启动

每次只在同一个 ROS master 上运行一套场景；结束时在启动终端按 Ctrl+C。

```bash
./nav.sh normal                    # 正常有结构场景：真实规划/控制/动力学闭环
./nav.sh corridor                  # 规定运动的光滑走廊定位实验，非闭环飞行
./nav.sh corridor adaptive_gate:=true heading_degrees:=90
./nav.sh demo                      # 45°光滑→立柱，自动方向门控演示
./nav.sh transition                # 入口障碍→40m光滑通道→出口障碍，全景预览
./nav.sh transition scene_variant:=structured
./nav.sh transition view:=top
./nav.sh transition view:=online
./nav.sh transition auto_start:=true
```

新场景起点 `(2,0,1.2)`、目标 `(63,0,1.2)`，通道 `x∈[10,50]、y∈[-2,2]`，高度 3 m。`structured` 向墙外增加凹槽，保留主通行空间。几何、射线、碰撞检查和静态图片使用同一份定义：[transition.yaml](src/lidar_nav_sim/config/transition.yaml)、[transition_geometry.py](src/lidar_nav_sim/scripts/navigation/transition_geometry.py)。

默认只展示，不发送任务。至少等待 12 秒、传感器及估计稳定且规划器连接后，`auto_start:=true` 才发送目标；预览已打开时，也可在加载 ROS 和工作区环境的另一终端调用 `rosservice call /transition/start`。

雷达量程默认 15 m，可通过 `lidar_range:=15.0` 设置。顶面默认只在参考视图中隐藏，仍参与扫描和碰撞。区域颜色/文字不会进入传感器。`/transition/reference/*` 只供显示，正常定位/规划/控制不订阅它。三张布局/窗口图片及飞行记录写入新建的本地 `runs/transition_时间戳/`。

带噪 IMU：

```bash
./nav.sh transition imu_profile:=noisy_bias imu_seed:=7
./nav.sh demo reliable_updates:=true imu_profile:=noisy_bias imu_seed:=7
```

`noisy_bias` 是受控合成扰动，**没有设备标定依据**。参数、单位、每样本白噪声及按 `sqrt(dt)` 离散的偏置游走见 [corridor_sim.py](src/lidar_nav_sim/scripts/corridor_sim.py) 的 `IMU_PROFILES`、`ImuErrorModel`。真值用于传感器生成、显示和评估；正常导航链不读取真值。

## 实验命令与功能开关

```bash
./nav.sh experiment auto --output "$PWD/runs/my_auto"
./nav.sh experiment geometry --output "$PWD/runs/my_geometry"
./nav.sh experiment imu-audit --output "$PWD/runs/my_imu_audit"
./nav.sh experiment inertial --help
./nav.sh experiment inertial --output "$PWD/runs/my_inertial" \
  --reuse-root "$PWD/runs/auto_degeneracy_004" \
  --profiles ideal noisy_bias --seeds 7 11 23 \
  --cases smooth_0 smooth_90 mixed_45 --variants previous coupled \
  --imu-init-seconds 2 --jobs 3
```

最后一条要求 `--reuse-root` 已有输入数据。**bag 和历史 runs 不随 Git 上传**；新机器应先运行 `experiment auto` 生成数据，并将 `--reuse-root` 指向生成目录。不能把未提供数据的历史结果当作新克隆后可直接重绘的结果。

- `adaptive_gate:=true`：现有几何退化检测、位置/速度方向门控和恢复。
- `consistent_planes:=true`：额外的当前扫描平面支持检查，默认关闭。
- `reliable_updates:=true`：实验候选组合（扫描支持筛选、mode 5 参数更新限制及一致重置）；默认关闭。理想/固定偏置改善明显，但噪声下存在回退。
- mode 4 冻结全部陀螺偏置仅作诊断；mode 6 仅用于一致重置对照。它们不是可靠定位的正式结论。

闭环定位因果对照的当前脚本保存在 [research/transition_localization_control](research/transition_localization_control/)。准确里程计与准确扫描注册**只用于明确标识的诊断实验**，不作为正常运行的可部署修复。`navigation_odom`、`navigation_cloud` 默认仍为 `/lio/odom`、`/cloud_registered`。

## 当前实现范围与已知结果

- 已实现单帧点云几何方向检测、方向选择性更新、结构恢复、审计记录、理想/偏置/噪声 IMU，以及可视化闭环过渡场景。
- 已确认假平面匹配可经旋转约束及状态相关性引入错误姿态/偏置更新。只冻结陀螺偏置不能普遍解决。
- 光滑通道闭环仍会漂移。一次正确目标高度试跑在约 88 秒碰撞；当前三组对照中，原链路和只替换里程计均碰撞，准确里程计与准确实时扫描注册配套后约 96.7 秒到达，距目标约 2.3 cm、最小机体余量约 24 cm。
- 这些是特定理想条件下的诊断证据，不是噪声鲁棒性、安全性或多次重复统计证明。模型尚未覆盖真实扫描畸变、接触动力学、标定误差等全部因素。
- 扩散学习入口为 `./nav.sh learning --help`，恢复学习独立位于`recovery_learning/`和`recovery_temporal/`。各轮权重与数据保存在原实验目录、不上传Git；离线实验已有多种子复核，尚无学习补偿导航闭环安全性结论。

简明结果与版本边界见 [docs/BASELINE.md](docs/BASELINE.md)。本机历次报告仍保存在被忽略的 `runs/`；这些文件没有删除。

## 论文方法—源码入口

| 方法内容 | 源码与函数 | 范围 |
|---|---|---|
| 几何退化检测、弱方向 | [geometry.hpp](src/FAST_LIO/include/degeneracy/geometry.hpp)：`ScanGeometryGate::observe` | 当前扫描法向信息矩阵及特征分解，不读取走廊方向真值 |
| 方向选择性更新 | [filter.hpp](src/FAST_LIO/include/degeneracy/filter.hpp)：`projected_update_covariance`、`inertial_update_projection`；[esekfom.hpp](src/FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp)：`update_iterated_dyn_share_modified` | 实际受限增益、状态更新及协方差处理；部分模式为实验消融 |
| 可靠平面筛选 | [geometry.hpp](src/FAST_LIO/include/degeneracy/geometry.hpp)：`supported_plane`；[laserMapping.cpp](src/FAST_LIO/src/laserMapping.cpp)：`h_share_model`、`scan_matching_guard_active` | 二维支持筛选；额外扫描/地图法向一致性由开关启用 |
| 方向坐标转换与接入 | [laserMapping.cpp](src/FAST_LIO/src/laserMapping.cpp)：`scan_gate.observe`、`scan_gate.projection` | LiDAR 弱方向经估计姿态/外参转为世界方向 |
| 恢复、滞回 | [geometry.hpp](src/FAST_LIO/include/degeneracy/geometry.hpp)：`ScanGeometryGate` | 连续可靠帧与增益渐进恢复；参数在 [lio.yaml](src/lidar_nav_sim/config/lio.yaml) |
| 仿真和离线核验 | [corridor_sim.py](src/lidar_nav_sim/scripts/corridor_sim.py)、[diagnostics.py](src/lidar_nav_sim/scripts/diagnostics.py)、[experiments.py](src/lidar_nav_sim/scripts/experiments.py) | 传感器扰动、配对回放、完整处理/误差审计；显示不属于算法 |

## 目录、来源与版本管理

保留现有 `src/FAST_LIO`、`src/ego-planner`、`src/MARSIM`、`src/livox_ros_driver`、`src/lidar_nav_sim` 结构和 `nav.sh` 入口。MARSIM 根目录 `CATKIN_IGNORE` 用于避免与 EGO 的工具包重名；仿真包单独编译所需 CPU 渲染器。

第三方固定提交、本地修改说明及补丁见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[upstream_sources.json](docs/upstream_sources.json)、[upstream_patches](docs/upstream_patches)。许可证按组件保留；参见 [LICENSE_NOTICE.md](LICENSE_NOTICE.md)。上游 `.gitignore`、`.gitmodules` 改为 `.upstream` 文本归档，统一仓库使用根 `.gitignore`，没有 gitlink/submodule。

Git 排除 `build/devel/install`、历史 `runs`、bag、训练数据、缓存、密钥、旧编译产物和大型上游宣传媒体；保留配置、源码、测试、运行地图、模型与材质。完整旧 Git 元数据在工作区外备份，不上传。

更详细的本机使用记录保留在 [README.txt](README.txt)，其中历史 runs 路径需要本机数据。

```bash
git switch learning-compensation       # Git 较旧时用 git checkout
git add src README.md docs
git commit -m "Describe the concrete change"
git push origin learning-compensation
```

阶段版本使用提交和标签保存，不将二进制、bag 或训练集混入源码提交。
