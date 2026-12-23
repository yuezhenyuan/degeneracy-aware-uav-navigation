激光雷达退化导航仿真工作区
========================

1. 从这里开始

工作区：~/nav_ws
编辑器打开 nav_ws.code-workspace 即可；统一命令入口是 nav.sh。
本说明是唯一的使用与代码定位入口。USAGE.txt 和 DEGENERACY_TESTS.txt 指向本文件。
build/、devel/ 是编译产物；runs/ 保存数据、实验报告和日志，编辑器搜索默认跳过这些目录。

  cd ~/nav_ws
  ./nav.sh build
  ./nav.sh test
  ./nav.sh demo

最后一条打开 45° 走廊的自动退化处理演示：先经过光滑无柱段，再看到柱子。
显示中青色为参考运动，橙色为 FAST-LIO 估计；黄色方向表示检测到的弱约束方向。
自动处理是否启用、方向增益与恢复状态以图中标签和 update_audit.csv 为准。

2. 自己写的代码集中在哪里

src/lidar_nav_sim/                 仿真、配置、实验与显示
  scripts/corridor_sim.py          场景 + 规定轨迹 + IMU + 激光射线，按顺序分为三节
  scripts/diagnostics.py           独立几何诊断 + 数据采集 + IMU/滤波更新分析
  scripts/experiments.py           ROS 进程管理 + 录制回放 + 四类实验 + 验收与绘图
  scripts/visualization.py         无人机标记、弱方向与恢复状态显示
  scripts/navigation/             普通闭环导航：场景、LIO 预测、导航检查
  scripts/compat/                 旧脚本名称的符号链接，不包含第二套实现
  config/lio.yaml                 FAST-LIO 参数及退化判定、恢复阈值
  launch/corridor_probe.launch     走廊实验总装；单个 corridor_sim 节点产生场景和传感器
  launch/sensing.xml              FAST-LIO、渲染器及算法开关
  launch/corridor_visualization.launch  显示节点和 RViz
  launch/normal.launch            普通闭环导航总装
  tests/test_corridor_geometry.py  12 项传感器、几何、IMU 积分及误差模型测试

src/FAST_LIO/include/degeneracy/   自动处理的 C++ 算法核心，仅两个文件
  geometry.hpp                    判断退化方向、方向增益、恢复状态、可靠平面匹配
  filter.hpp                      惯性耦合投影与受限增益的 Joseph 协方差更新
src/FAST_LIO/tests/test_degeneracy.cpp  集中运行原来的四组 C++ 测试

FAST-LIO 的接入位置保留在上游文件中：
  src/FAST_LIO/src/laserMapping.cpp
    ScanGeometryGate scan_gate：门控状态实例。
    scan_gate.observe：在每帧去畸变点云上判断约束方向。
    scan_gate.projection：把方向与增益转到预测状态对应的世界系。
    supported_plane：自动模式下剔除共线或不可靠的地图平面匹配。
  src/FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp
    update_S、projected_update_covariance：限制测量修正并更新协方差。

算法流程：
  去畸变点云 -> 局部可靠法向 -> 法向信息矩阵的特征分解
  -> 各方向增益及恢复计数 -> 投影 LiDAR 更新 -> 受限增益与协方差更新
弱方向暂时依靠 IMU 预测，仍保留侧墙等可靠方向的测量修正。
方向来自当前点云和预测姿态；算法不读取参考位置、走廊朝向或柱子出现位置。
diagnostics.py 的几何诊断和真值仅用于评估，不控制算法。

配置默认值：enter_ratio=0.003，exit_ratio=0.01，recovery_frames=5，recovery_step=0.2。
这些是当前理想走廊实验的参数，尚未验证为通用传感器阈值。

3. 手动运行

  ./nav.sh normal
    普通有结构场景的闭环导航：LIO -> EGO 规划 -> 无人机动力学。

  ./nav.sh corridor
    无柱走廊，默认原版测量更新逻辑，不启用自动门控。

  ./nav.sh corridor adaptive_gate:=true
    无柱走廊，自动判断退化并限制弱方向更新。

  ./nav.sh corridor adaptive_gate:=true heading_degrees:=90
    换成 90° 朝向，验证不是硬编码世界 x 方向。

  ./nav.sh demo
    45° 无柱到有柱场景，展示退化判断、调整、恢复全过程。
    默认 length=120，pillar_start=18，distance=32，duration=40。
    柱子实际位置由 spacing 和柱子分布生成，不一定恰为 18 m。

每条仿真命令都可以追加 rviz:=false；退出时在启动终端按 Ctrl+C。
关闭上一组仿真后再启动下一组，避免相同 ROS 话题混在一起。
单独的已知 x 轴对照开关是 suppress_corridor_x_lidar:=true，不能与 adaptive_gate 同时启用。

4. 自动实验（使用新的输出目录）

  ./nav.sh experiment auto --output ~/nav_ws/runs/my_auto
    0°、90° 无柱与 45° 无柱到有柱，分别录制同一数据并对照 baseline/automatic。

  ./nav.sh experiment auto --output ~/nav_ws/runs/my_replay \
    --reuse-root ~/nav_ws/runs/auto_degeneracy_004 --rate 1
    复用已有三组 bag；每组的两个算法收到的点云与 IMU 用数量、SHA256 核对。

  ./nav.sh experiment axial --output ~/nav_ws/runs/my_axial
    同一无柱 bag，比较 baseline 和提前指定世界 x 方向的约束屏蔽。

  ./nav.sh experiment geometry --output ~/nav_ws/runs/my_geometry
    无柱/有柱实时仿真，比较几何约束与定位误差。

  ./nav.sh experiment imu-audit --output ~/nav_ws/runs/my_audit
    对照独立 IMU 积分、滤波预测和 LiDAR 更新。

  ./nav.sh diagnostics analyze ~/nav_ws/runs/my_audit/smooth
    对已采集的单组实验重新生成 IMU/更新分析。

实验输出含 CSV、summary.json/comparison.json 和图像，保存在指定目录。
experiment auto 的 --cases 可选 smooth_0 smooth_90 mixed_45，--port 可指定隔离的 ROS master。
所有子命令使用 --help 查看各自参数。采集、回放、绘图共用一套实现。

5. 编译和验证

  ./nav.sh build
    编译整个 catkin 工作区。
  ./nav.sh test
    C++：0/37/90° 方向识别、恢复/重入、横向约束、60 个受限增益协方差算例、
         共线与转角平面剔除、重力模型一致性；保留 assert，Release 下也执行检查。
    C++ 另含陀螺敏感方向、组合加速度约束、显式 Joseph 检查，共 7 组。
    Python：12 项传感器、运动、几何、三轴积分、噪声统计与 bag 公平性测试。

2026-12-05 代码整理的历史验证：
  runs/build_logs/organization_build.log        整个工作区编译
  runs/build_logs/organization_tests.log        单元测试
  runs/code_organization_verification_001/      原三组 bag 的完整对照回放
  runs/code_organization_live_001/              合并仿真节点的实时验证
结果：编译、四组 C++ 测试、8 项 Python 测试及三组回放的 72 项验收均通过。
自动模式结果与历史记录一致；baseline 数值波动记录在验证目录 RESULTS.txt/before_after.json。
本次整理前涉及合并与移动的代码备份：
  runs/code_organization_backup_001/before.tar.gz

6. 原文件合并关系与边界

corridor_scene.py + corridor_probe.py + corridor_lidar.py -> corridor_sim.py
scan_geometry.py + collect_corridor.py + analyze_update_audit.py -> diagnostics.py
run_auto_degeneracy.py + run_axial_ablation.py + run_corridor_comparison.py
  + run_update_audit.py -> experiments.py
probe_visualization.py -> visualization.py
scan_degeneracy.hpp + supported_plane.hpp -> degeneracy/geometry.hpp
directional_update.hpp -> degeneracy/filter.hpp
四个 test_*.cpp -> tests/test_degeneracy.cpp

旧根目录命令 run_normal.sh、run_corridor.sh、compare_corridors.sh 通过符号链接继续工作。
旧 rosrun 脚本名称通过 scripts/compat/ 中的符号链接继续工作。
如直接导入 Python 函数，请改用上面的新模块名称；旧绝对脚本路径已合并。
上游 FAST_LIO、ego-planner、MARSIM、livox_ros_driver 的主体目录保留，便于编译和更新。
历史 runs/、bag 与 source_snapshot 保留原样，不作为当前源码。

当前走廊实验使用规定轨迹和理想 IMU，用于验证定位退化处理；不是闭环安全飞行实验。
普通导航的动力学、规划在 normal.launch 中。把自动退化处理接入完整闭环和真实噪声模型，
仍需单独验证。2026-12-05 的整理只调整代码、入口和文档。后续算法与传感器模型改动见第 7 节。

7. 退化时的惯性耦合保护与带噪 IMU 重测（2026-12-07）

新增惯性耦合保护目前是实验开关，工作区启动配置默认关闭；原自动退化门控继续保留。
显式指定 guard_inertial_updates:=true 时启用，默认 inertial_guard_mode:=2。
原因：理想数据显著改善，但带噪/未知偏置重测仍存在变差的反例，尚未验证为通用修复。
它同时保护：
  a) 会将重力旋入弱方向的陀螺零偏修正；
  b) 姿态、加速度偏置、重力的组合修正，使其不凭弱几何改变该方向的净加速度。
几何恢复后保护随原有方向增益一起解除，不固定世界 x 轴。
姿态和其他可靠方向继续更新；新保护使用显式 Joseph 协方差乘积，避免相减形式在病态条件下失去数值正定性。
算法核心在 FAST_LIO/include/degeneracy/filter.hpp 的 inertial_update_projection。

对照开关：
  guard_inertial_updates:=false  原自动版，仅原有位置/速度门控
  inertial_guard_mode:=1         仅陀螺零偏保护的消融版本
  inertial_guard_mode:=2         组合加速度一致性保护（实验开关启用后的默认模式）
  inertial_guard_mode:=3         只保护组合加速度，允许陀螺零偏更新的消融版本
关闭 adaptive_gate 时以上保护均不生效。

实时运行带噪演示：
  ./nav.sh demo guard_inertial_updates:=true imu_profile:=noisy_bias imu_seed:=7
  ./nav.sh corridor adaptive_gate:=true guard_inertial_updates:=true imu_profile:=noisy_bias imu_seed:=7

IMU 误差只在传感器生成端加入，模型在 scripts/corridor_sim.py 的 ImuErrorModel。
目前三种 profile，单位均明确为每个采样点的白噪声标准差和每 sqrt(s) 的偏置游走：
  ideal：       原理想模型。
  noisy_bias：  加速度白噪声 0.02 m/s²，角速度白噪声 0.0005 rad/s；
               初始加速度偏置 [0.01,-0.008,0.005] m/s²；
               初始陀螺偏置 [0.0005,-0.0004,0.0003] rad/s；
               随机游走系数分别 0.0002 m/s²/sqrt(s)、0.00001 rad/s/sqrt(s)。
  stress：      加速度/角速度白噪声 0.05 m/s²、0.002 rad/s；
               初始偏置 [0.04,-0.03,0.02] m/s²、[0.002,-0.0015,0.001] rad/s；
               随机游走系数分别 0.001、0.00005。
这些是明确指定的合成实验条件，不是某个硬件 IMU 的实测标定。
偏置真实存在于仿真测量中、对滤波器未知；没有用偏置真值重置状态或扣除误差。
IMU 消息不提供参考姿态，参考轨迹和偏置真值仅作离线评估。

统一配对实验入口：
  ./nav.sh experiment inertial --output ~/nav_ws/runs/my_inertial \
    --profiles ideal noisy_bias --seeds 7 11 23 --jobs 3 --imu-init-seconds 2

上述命令依次运行相同场景的原自动版 previous 与保护版 guarded。
ideal 仅运行一次；noisy_bias 对三个朝向各运行三个种子。
加 --variants baseline previous gyro_only guarded 可做完整四种算法对照。
加 --profiles stress --seeds 7 可单独复测较大噪声/偏置。
--jobs 1..3 对应独立 ROS master，默认 1；--port 指定起始端口。
所有输出目录必须是新目录，历史数据不会覆盖。

实验在原 bag 上只改变 IMU 测量；点云、参考轨迹、时间戳逐项保留。
种子确定后生成一次新 bag，再回放给各算法，以消息数量与 SHA256 核对公平性。
新增 imu_truth.csv 仅用于离线评估，未作为算法输入话题。
采集的 imu.csv 增加 wx、wy；独立 IMU 分析支持三轴积分，兼容旧文件。
完整测试包含原四组 C++ 测试、新增陀螺通路/加速度一致性与协方差检查，
以及 12 项 Python 测试（含误差统计、随机游走尺度、bag 修改范围与可重复性）。
本轮结果保存在 runs/inertial_guard_001，具体完成情况、数值与局限以其中 RESULTS.txt 为准。

带噪模型的实时入口默认使用 2 秒静止初始化（imu_init_seconds）；理想模型保持历史初始化。
配对回放需显式加 --imu-init-seconds 2，新旧算法共同应用同一时长；默认 0 用于复现历史短初始化。
初始化需要无人机静止，这是对 FAST-LIO 既有初始化假设的延长，不能在运动中无条件平均。
本轮同时保留短初始化的带噪反例，不能把所有结果都解释为惯性耦合保护单独带来的改善。

消融 mode=3（acceleration_only）在 0° 探针中也失败：理想末端约 0.90 m，
带噪种子7约 11.64 m，仅保留用于复现，不作为导航推荐配置。
传统 experiment auto 默认仍使用原自动门控；显式加 --guard-inertial-updates 才启用新实验保护。
惯性耦合实验 inertial 的 previous/guarded/gyro_only/acceleration_only 均在输出中明确标注。

8. 当前点云支持检查与完整回放（2026-12-07）

新增 consistent_planes 开关，默认 false。开启后，用当前原始点云中 30 个近邻
独立检查局部平面支持，并检查其法向是否与地图匹配平面相差不超过 0.1 rad。
邻域需通过既有的二维支持、平面残差和半径检查。目的是拒绝墙地交界、
体素平均等形成、但当前观测并不支持的假平面；可靠匹配仍可更新姿态和偏置。
不读取走廊方向、真值、零偏真值或水平姿态；当前点云与地图的法向都使用
估计旋转转换到同一坐标系后比较。关闭开关保留此前自动版的匹配规则。

手动对比（两次实时生成并非严格同输入，严谨比较请用下面的 bag 回放）：
  cd ~/nav_ws
  ./nav.sh demo consistent_planes:=false
  ./nav.sh demo consistent_planes:=true
  ./nav.sh demo consistent_planes:=true imu_profile:=noisy_bias imu_seed:=7

严格配对回放入口：
  ./nav.sh experiment inertial --output ~/nav_ws/runs/自行选择未使用的新目录 \
    --reuse-root ~/nav_ws/runs/degeneracy_causal_001/datasets \
    --profiles ideal bias_positive bias_negative noisy_bias --seeds 7 11 23 \
    --cases smooth_0 smooth_90 mixed_45 pillars_0 turn_mixed_45 \
    --variants previous consistent --imu-init-seconds 2 --jobs 3
  previous 是此前自动版；consistent 只增加当前点云支持检查。
  freeze_gyro / inertial_guard_mode:=4 是退化期间暂停全部陀螺偏置测量修正的
  诊断版，不能作为正式策略。传播及原有位置/速度门控仍正常运行。
  旧 gyro_only (mode 1) 是方向选择性偏置保护，与 mode 4 不同。

回放结束会继续发布时钟以处理末尾队列，确认最后一帧审计时间戳等于 bag
最后一帧 LiDAR 时间戳后才收尾。drain_check.json、输入哈希、参数快照及
每次回放的二进制哈希用于核验。trace_matches:=true 额外记录每帧第一轮
全部匹配残差/雅可比/偏置增益，并记录所有迭代的汇总；该日志影响耗时。

新增正、负固定偏置条件仍为受控扰动，并非设备标定。noisy_bias 的白噪声
是单采样标准差；偏置随机游走按 sqrt(实际 dt) 离散。传感器参数和滤波器
配置分别记录，不向估计器提供真实偏置。yaw_duration 可指定缓慢转动时长。
新一轮消融、验证和报告均保存在 runs/degeneracy_causal_001；历史目录保留。

9. 最新候选与完整配对验证（2026-12-08）

当前结论以 runs/degeneracy_causal_001/RESULTS.txt 为准。
第7节的 guarded/mode2 是旧实验，第8节的 consistent 是只检查平面的消融。
它们均保留用于复现；最新候选为 coupled/mode5，不默认启用。
最新候选理想走廊明显改善，但带噪有反例，尚未成为通用可靠定位方案。

手动启动（实时生成，比较数字请使用同bag回放）：
  cd ~/nav_ws
  ./nav.sh demo reliable_updates:=true
  ./nav.sh demo reliable_updates:=true imu_profile:=noisy_bias imu_seed:=7
原自动版：
  ./nav.sh demo reliable_updates:=false
需要停止前一次实验后再启动下一次；理想演示沿用历史初始化，带噪默认静止2秒。
reliable_updates 一并启用自动退化检测、退化时扫描支持检查和mode5参数更新限制。
关闭该开关、且不单独启用其他实验开关时保留旧自动版行为。

最新候选做两件事：
  退化期间删除当前点云不支持的地图平面匹配，包含其旋转雅可比；
  保留姿态/全部陀螺偏置更新，仅协调加计偏置与重力更新，限制弱方向净加速度修正。
位置/速度仍用原有方向门控。结构恢复后平稳撤销限制，健康场景保留原匹配。
使用实际受限增益的Joseph协方差，以及修正后的S2切空间导数和误差重置。
不会使用走廊方向真值、真实零偏或已知水平姿态。
暂停全部陀螺偏置mode4只用于诊断；mode6为仅修正协方差/重置的对照。

严格配对（输出必须选择未使用的新目录）：
  ./nav.sh experiment inertial --output ~/nav_ws/runs/my_coupled_comparison \
    --reuse-root ~/nav_ws/runs/degeneracy_causal_001/datasets \
    --profiles ideal bias_positive bias_negative noisy_bias --seeds 7 11 23 \
    --cases smooth_0 smooth_90 mixed_45 pillars_0 turn_mixed_45 \
    --variants previous coupled --imu-init-seconds 2 --jobs 3
每个条件只生成一次传感器数据，各算法回放同一bag。主验证统一2秒初始化。
传感器参数metadata.json/imu_truth.csv与滤波配置parameters.json分别保存。
噪声/偏置为受控扰动，未经具体设备标定。转动场景为16秒缓慢转30°。

本轮最终结果：
  runs/degeneracy_causal_001/RESULTS.txt              结论及全部条件简表
  runs/degeneracy_causal_001/metrics.csv              69次有效回放完整指标
  runs/degeneracy_causal_001/recovery_metrics.json    恢复前后分段指标
  runs/degeneracy_causal_001/verification.json        输入/完整性/数值检查
  runs/degeneracy_causal_001/coupled_validation_002/  最终60次原自动版/候选配对
  runs/degeneracy_causal_001/reset_ablation/          9次一致重置/冻结偏置消融
  runs/degeneracy_causal_001/*comparison.png          理想/非理想/恢复图
  runs/degeneracy_causal_001/final_report.py          重建报告和图
早期扫描支持阶段另有73次有效回放，核验归档planes_verification.json。
原始与失败原型均保留；不把遗漏末帧或未完成条件放入最终表。

算法位置（路径均相对 ~/nav_ws/src）：
  FAST_LIO/src/laserMapping.cpp                         当前点云支持、匹配筛选、审计
  FAST_LIO/include/degeneracy/geometry.hpp               几何检测与恢复
  FAST_LIO/include/degeneracy/filter.hpp                 mode4/5/6增益与协方差工具
  FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp      实际更新、Joseph和误差重置
  FAST_LIO/include/IKFoM_toolkit/mtk/types/S2.hpp         重力切空间导数
  lidar_nav_sim/scripts/corridor_sim.py                  传感器生成
  lidar_nav_sim/scripts/experiments.py                   同数据回放、末帧排空和核验
visualization.py仅负责显示，不是定位算法。

10. 入口障碍区 → 退化通道 → 出口障碍区（2026-12-08）

打开布局（默认悬停，不自动发任务，自动打开RViz和三张导出图片）：
  ./nav.sh transition
  ./nav.sh transition scene_variant:=structured
开始自动导航（先等待至少12秒及估计状态稳定，再向EGO发送终点）：
  ./nav.sh transition auto_start:=true
已经打开布局后，也可在另一个已source的终端调用：
  source /opt/ros/noetic/setup.bash
  source ~/nav_ws/devel/setup.bash
  rosservice call /transition/start
调用前需 /transition/ready=true。在线视图中的RViz 2D Nav Goal也受相同就绪检查，默认高度1.2m。
全景视图只提供交互/移动/选择工具，避免查看布局时误点发出任务。
任务发送一次；重新试跑先Ctrl+C结束原场景，再启动新场景。

选项：
  scene_variant:=smooth|structured    平整通道 / 向墙外凹进0.5m的结构通道
  view:=oblique|top|online            全景斜俯视 / 全景俯视 / 起点附近在线视图
  lidar_range:=15.0                   雷达量程m，默认15m
  imu_profile:=ideal|noisy_bias       复用已有传感器扰动配置；imu_seed:=7
  mission_timeout:=180.0              导航任务超时秒数，不含先看布局的等待时间
  rviz:=false open_images:=false      关闭窗口/自动打开图片（无桌面时使用）

入口[0,10]×[-4,4]、通道[10,50]×[-2,2]、出口[50,65]×[-4,4]，高度3m。
起点(2,0,1.2)，目标(63,0,1.2)。六根立柱沿用请求位置与半径，没有调整。
结构版仅向侧墙外添加凹槽（宽0.6m、深0.5m、间隔2.5m），主通行空间相同。
初版0.25m凹槽的扫描信息不足，因此调整为0.50m；不是修改算法阈值。
扫描PCA几何指标来自真实生成点云，不依据区域坐标标注退化。

参考视图：
  REFERENCE physical surfaces：完整实体墙/地面/柱子。
  REFERENCE ceiling：默认隐藏顶面，勾选可显示；雷达始终扫描真实顶面。
  DISPLAY ONLY regions start goal：半透明区域、边界、起终点，仅作显示。
  UAV body rotors and locator：估计位置的机体/桨叶和便于全景辨认的光环。
  LIVE raw LiDAR（黄）/ESTIMATED accumulated scans（青）在全景默认关闭，避免遮挡布局；
  view:=online默认打开。ESTIMATED path（绿）、TRUTH path（紫）、EGO规划轨迹分别显示。
  Views面板或启动view参数可切换俯视与斜俯视；全景初始视角覆盖65m完整场景。

参考地图使用 /transition/reference/* 独立命名空间，定位/规划/控制均不订阅。
现有算法链保持：FAST-LIO /Odometry → lio_predictor /lio/odom → EGO →
traj_server → SO3控制器 → quadrotor_simulator_so3动力学。
采用现有自动几何门控版；实验性consistent_planes及惯性参数保护均关闭。
真值仅供射线/IMU生成、显示与离线评估；固定初始TF为world→camera_init=(2,0,1.2)。
传感器使用与既有走廊相同的解析射线方式（10Hz、360°、±45°，1°/2°角采样），
IMU来自200Hz真实动力学输出后叠加既有ImuErrorModel；noisy_bias仍为受控扰动。
EGO仅使用估计点云/里程计，地图x尺寸扩为140m以容纳61m局部坐标终点；
对应地面高度-1.25m、虚拟顶面1.8m；速度/加速度、膨胀及控制增益沿用正常入口。
EGO原手动目标回调硬编码局部高度1m。新增fsm/use_waypoint_height输入适配开关：
normal默认false保持原行为；transition为true，正确采用目标局部z=0（世界z=1.2m）。
这只修正任务高度输入，不更改EGO的优化、避障或重规划算法。

几何、渲染与评估位置：
  config/transition.yaml                              独立布局和传感器/任务参数
  scripts/navigation/transition_geometry.py            实体矩形面/立柱、射线、碰撞与图片导出
  scripts/navigation/transition.py                     动力学IMU转发、显示、就绪门控与任务评估
  launch/transition.launch                            新场景总装，复用normal.launch
  config/transition_oblique.rviz / transition_top.rviz / transition_online.rviz
以上路径均相对src/lidar_nav_sim。
normal.launch/planner.xml/sensing.xml新增可配置参数，原有默认值保持。

碰撞检查用保守0.33m球半径：现有动力学机臂0.26m+桨叶0.062m。
平面/立柱来自同一几何，检查起终点、接口开放、顶面和连通性；额外叠加0.30m
地图膨胀后，在1.2m高度仍存在贯通路线。碰撞是评估结果，不向控制器反馈真值。

每次启动创建新的runs/transition_时间戳目录，/transition/output_dir给出实际路径。
生成layout_top.png、layout_oblique.png、rviz_actual.png（真实RViz窗口截图）；
geometry.json、configuration.json、flight.csv、scan_geometry.csv和mission_result.json。
无桌面或未启动RViz时不伪造截图；查看capture.log。自动截图/打开图片需要当前X11桌面。
当前交付的检查结果、图片、试跑日志和原算法哈希见 runs/transition_scene_001/RESULTS.txt。

11. 新场景定位因果对照（2026-12-08，仅诊断实验）

结果见 runs/transition_odom_control_001/RESULTS.txt。
A：原有/lio/odom + FAST-LIO注册点云。
B：准确仿真里程计供规划/控制，仍使用FAST-LIO注册点云。
C：准确里程计 + 用准确位姿注册实际15m雷达扫描；不提供完整参考地图。
三组场景、IMU、FAST-LIO、EGO优化/控制参数相同，物理飞行轨迹随闭环反馈不同。
这不是同bag定位精度评测，而是定位输入对闭环结果的受控干预。

仅新增话题路由参数navigation_odom、navigation_cloud，默认仍是/lio/odom、/cloud_registered，
不改变正常运行。准确位姿适配器只保存在实验目录accurate_odom.py，正常launch不启动它。
B/C明确使用仿真真值作为诊断输入，不能作为可部署的定位修复或真实导航成功证明。
C只变换本次扫描已经收到的回波，保留雷达量程、遮挡和时间戳；FAST-LIO本身仍不读取真值。
输入参数、实际订阅图、二进制哈希、完整飞行CSV、状态bag及对比图均保留在新目录。

11. 定位—规划协同基础（2026-12-17）

新增独立入口，保持历史normal/transition入口；不启用学习补偿，不改EGO算法或参数：
  ./nav.sh collaboration
  ./nav.sh collaboration scene_variant:=structured
  ./nav.sh collaboration auto_start:=true rviz:=false
  ./nav.sh collaboration imu_profile:=noisy_bias imu_seed:=7
  ./nav.sh collaboration-experiment --output ~/nav_ws/runs/my_collaboration_pair

最后一条串行运行结构丰富正常对照、40m光滑通道，共用起终点/出口错位立柱。
输出目录必须是新目录，独立ROS master默认11571/11572，只停止本程序的进程。
当前实际执行的实验见 runs/collaboration_20261217_001/RESULTS.txt。
传感器/噪声复用既有模型；首轮配对使用ideal以隔离几何因素，未宣称带噪声鲁棒性。
当前是真实控制驱动的SO3动力学仿真，未迁移Gazebo；碰撞是几何检测，不含接触力响应。

模块：
  config/collaboration.yaml：独立场景；墙面/扫描/碰撞复用transition_geometry.py。
  launch/collaboration.launch：复用normal.launch、现有任务和传感器生成器。
  msg/LocalizationStatus.msg：统一定位状态和退化信息。
  scripts/collaboration/status_bridge.py：精确时间戳配对Odometry/update_audit，无真值输入。
  scripts/collaboration/recorder.py：纯记录节点，真值不反馈给定位/规划/控制。
  scripts/collaboration/run_experiments.py：自动任务、录包关闭、图表和指标。
  tests/test_collaboration_interfaces.py：状态/协方差/偏置/场景连通性测试。

/localization/status按扫描时间戳提供：可靠方向矩阵(camera_init)、三方向增益、
特征值/比值、几何有效性、正常/退化/恢复/无效状态、位置协方差、偏置及重力估计。
矩阵是可靠方向更新矩阵，不是弱方向矩阵，0表示该方向不可靠，1表示完全更新。
它预留给后续各向异性安全距离/风险代价；本阶段EGO仍使用原固定膨胀距离。

修正FAST-LIO位置/姿态协方差索引，并将右扰动姿态协方差转换到世界固定轴约定。
新入口的高频预测用定位器估计偏置/重力；旧normal入口默认保持原预测模式。
/localization/status的协方差属于原始扫描后验；/lio/odom仍沿用最近扫描协方差，
未实现完整IMU频率协方差传播。风险接口应使用/localization/status及其原时间戳，
不得把高频预测消息中的沿用值当作新传播的协方差。

导航输入固定为/lio/odom与/cloud_registered；/sim/ground_truth和/transition/reference/*
仅供传感器生成/显示/评价，不能成为算法辅助输入。新启动不加载历史准确真值适配器。
原FAST-LIO二进制及相关源码保存在本轮before.tar.gz，normal.launch原件单独补充备份。

12. 退化恢复局部地图重建对照（2026-12-19）
独立入口：roslaunch lidar_nav_sim recovery_rebuild.launch rebuild:=true output_dir:=/绝对路径/新目录
A用rebuild:=false，B用rebuild:=true；两组统一启用顶面硬边界与机体竖直裕量保护。
模块、参数、串行六次实验和分析命令见 docs/LOCAL_MAP_REBUILD.md。
