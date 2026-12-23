# 第三方来源与本项目修改

本仓库将下列上游代码以普通源码目录保存，避免克隆后子模块为空。原 Git 元数据在工作区外完整备份；上游提交和整理前状态详见 [docs/upstream_sources.json](docs/upstream_sources.json)。

| 目录 | 上游 | 导入提交 | 随附许可说明 |
|---|---|---|---|
| `src/FAST_LIO` | https://github.com/hku-mars/FAST_LIO | `7cc4175de6f8ba2edf34bab02a42195b141027e9` | 原 `LICENSE` 为 GPL v2；原 `package.xml` 仍有 BSD 字样，两者差异如实保留 |
| `src/FAST_LIO/include/ikd-Tree` | https://github.com/hku-mars/ikd-Tree | `e2e3f4e9d3b95a9e66b1ba83dc98d4a05ed8a3c4` | 此 checkout 未独立附 LICENSE；保留其 README、源码及父项目声明，不补造授权 |
| `src/ego-planner` | https://github.com/ZJU-FAST-Lab/ego-planner | `bfda51284c8c1b476043255a8145ef925a3778a5` | 原 `LICENSE` 为 GPL v3，各内嵌组件保留自己的声明 |
| `src/MARSIM` | https://github.com/hku-mars/MARSIM | `2a287bb196eb35375636c3aa6ac6c6be45ebb1f3` | 原 `LICENSE` 为 GPL v2，各内嵌组件保留自己的声明 |
| `src/livox_ros_driver` | https://github.com/Livox-SDK/livox_ros_driver | `3d240d5666129e1a3052e78ee8487a04b08fdda3` | 原 `LICENSE.txt` 对列出的驱动部分采用 MIT；保留内嵌 FastCRC 等单独说明 |

`src/lidar_nav_sim` 是本项目集成、仿真、实验与显示代码，`package.xml` 已声明 GPL-2.0，并补齐对应许可证全文。它调用多个具有各自许可证的上游组件；根目录没有把它们重新统一授权。

## 本地修改边界

2026-12阶段更新继续保留以上上游许可和来源，不重新授权第三方代码。新增变更包括：FAST-LIO的导航协方差输出和扫描诊断接口；EGO局部地图恢复重建、制动／重新规划接口及虚拟顶面保护修复。具体实现分别见`src/FAST_LIO/include/navigation_covariance.hpp`、`src/ego-planner/src/planner/plan_env/src/recovery_map.cpp`及`plan_manage`中的接口接入。本项目没有将学习模型接入EGO优化器；这些接口修改不等于导航可靠性已验证。

- FAST-LIO：新增 `include/degeneracy/geometry.hpp`、`filter.hpp` 和集中测试；接入方向门控、可靠平面筛选、实验性参数限制、状态审计；调整滤波更新/重置与 IMU 初始化等集成代码。
- EGO：目标高度输入适配（默认保留原行为）、可视化配色/接口、正常动力学 IMU 比力输出和首次命令前静止初始化，以及工具包构建兼容修改。优化算法未为本次整理重写。
- MARSIM：根 `CATKIN_IGNORE`，避免与 EGO 重复工具包；所需 CPU 渲染器由 `lidar_nav_sim` 编译。
- Livox 驱动及 ikd-Tree：整理前无工作区源码修改。
- 本次仓库整理：集中忽略规则；上游忽略/子模块定义以 `.upstream` 后缀保留；移出内部 Git 元数据；补齐文档、研究脚本和相对工作区路径。上游宣传媒体与生成物未纳入提交，运行地图/模型保留。

整理前已有跟踪文件的修改补丁保存在 [docs/upstream_patches](docs/upstream_patches)，新增文件在统一仓库中直接跟踪。该补丁用于辨认导入前的本地修改，不包含本次目录归档及文档整理。

原作者、版权、引用和许可声明保留在各组件源码和 README 中。Livox-SDK、ROS/catkin 以及系统依赖属于外部安装依赖，不把本机安装文件冒充本项目源码。
