# 退化恢复后的EGO局部地图重建对照

入口：`src/lidar_nav_sim/launch/recovery_rebuild.launch`。保留原有场景入口，关闭扩散补偿，使用原65m场景、15m雷达、理想IMU、原定位器与EGO优化器。输出目录必须新建，避免覆盖。

```bash
cd ~/nav_ws
source /opt/ros/noetic/setup.bash
source devel/setup.bash
# A：统一顶面修复，原有规划流程
roslaunch lidar_nav_sim recovery_rebuild.launch rebuild:=false output_dir:=$HOME/nav_ws/runs/rebuild_manual_A
# B：统一顶面修复，增加恢复联锁
roslaunch lidar_nav_sim recovery_rebuild.launch rebuild:=true output_dir:=$HOME/nav_ws/runs/rebuild_manual_B
```

批量六次（A/B交替，各三次）与离线分析：

```bash
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 src/lidar_nav_sim/scripts/collaboration/run_rebuild_experiments.py "$HOME/nav_ws/runs/rebuild_NEW"
/usr/bin/python3 src/lidar_nav_sim/scripts/collaboration/analyze_rebuild_experiments.py "$HOME/nav_ws/runs/rebuild_NEW"
```

## 先核实的建图事实

当前点云分支每次有效扫描都清空机体附近x/y ±8m、z ±5m的**膨胀占据数组**，再写入该帧点云。因此窗口内普通历史障碍约保留一个扫描周期（10Hz下约0.1s）；没有时间TTL，窗口外旧占据可能无限期保留，直到再次进入清除窗口或显式清空。它不是持续融合全历史点云的概率地图。FAST-LIO内部地图完全独立。

B清空EGO全缓存，是为了确保窗口外旧占据也被丢弃；同时清空相关概率/射线缓存，并启用重建代次的观测掩码。只在真实新扫描射线经过的体素记录观测。未观测体素在占据查询和轨迹发布检查中保持阻挡，不因占据数组清零而成为自由空间。

## 模块

- `plan_env/src/recovery_map.cpp`：EGO清图服务、观测掩码、重建就绪统计。
- `plan_env/include/plan_env/grid_map.h`：统一顶面硬边界查询及发布前安全接口。
- `plan_env/src/grid_map.cpp`：竖直膨胀参数和扫描接入；未改变优化代价。
- `plan_manage/src/ego_replan_fsm.cpp`：暂停/恢复服务；使用已有紧急悬停曲线替换旧轨迹；恢复后保留目标，从当前估计状态重建全局参考轨迹。
- `scripts/collaboration/recovery_coordinator.py`：仅订阅`/localization/status`，依次执行制动、清图、等待新观测、恢复。
- `map_snapshot_recorder.py`：2秒一次注册扫描快照，只记录，不反馈算法。
- `run_rebuild_experiments.py`：串行隔离ROS master、录包、进程关闭、相同停滞退出条件。
- `analyze_rebuild_experiments.py`：仅离线使用真值，计算误差、净距、实际目标距离、规划高度与末端墙相对位置。

## B的联锁顺序

至少10帧实际DEGRADED后出现RECOVERING/HEALTHY，触发已有悬停曲线并暂停FSM。等待估计速度低于0.08m/s持续0.5s，且至少5帧HEALTHY，再清空EGO缓存。之后至少10帧新扫描、5000个射线观测体素、最新扫描年龄小于0.3s且保持几何健康，才允许重新规划。就绪只代表允许尝试规划，不等于所有未来路径均已观测；未知空间保护持续开启，缺少安全路径时允许失败或保持悬停。15秒制动/观测失败时保持联锁，不冒险恢复。

`/planning/pause_rebuild`为SetBool服务；`/planning/rebuild_map`及`/planning/map_readiness`为Trigger服务；`/recovery/events`为审计事件。它们不访问真值或FAST-LIO内部地图。

## 统一修复与兼容性

新入口A/B均启用：顶面camera_init z=1.8m、机体球裕量0.33m，即球心上限等价世界z=2.67m；竖直膨胀0.33m。顶面在占据查询中硬限制，且完整发布曲线再次检查，补上原优化器只检查前2/3的缺口。EGO优化器代码和损失不变。

旧入口默认关闭硬顶面，默认竖直膨胀仍0.1m，保持历史行为；新入口显式启用修复。新清图和暂停服务在未调用时不改变定位或规划流程。

六次共享180秒任务超时；此外，飞行75秒后若估计位置连续30秒范围小于0.2m且末速度低于0.08m/s，实验程序记录`planning_blocked`并结束。这只是两组一致的评估停止规则，不将真值反馈给导航。需结合`runner_stop.json`解释场景进程关闭时的`interrupted`标记。

安全净距使用原场景同一几何定义和0.33m保守球，负值为几何相交；该动力学没有接触力。任务到达仍要求真实位置与估计位置均接近固定目标，并稳定停留。

## 解释边界

A/B不是同一数据的回放：B悬停与恢复会改变后续轨迹、测量和飞行时长。位置RMSE变化不能直接解释为定位算法改善。B同时包含联锁、清图及未知空间保护，不能把差异单独归因于清图。重建EGO地图不修正定位漂移，也不移动固定目标；恢复后仍可能存在目标落到末端墙后的矛盾。
