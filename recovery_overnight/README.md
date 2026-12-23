# DARD-Nav 4.4 独立后台实验

> 历史版本说明：本轮legacy搜索已停止，新增300条采集已完成。本文保留原始部署协议；请勿照本文重新启动无限期旧搜索。后续有限调度实现见[`recovery_temporal/`](../recovery_temporal/README.md)，最终结果及下一步见[阶段报告](../reports/decision_20261223/REPORT.md)。以下路径和状态仅对应当时实验机器。

本模块不修改原 FAST-LIO、扩散模型或 EGO 核心。入口采用 Python 模块，不调用大模型/API。

本轮本地目录：`/home/butterfly/nav_ws/runs/recovery_overnight_20261220_002`（实际暂存于根分区 `/tmp/第二篇小论文相关数据/恢复校正通宵实验/20261220_002`）。服务器持久目录：`/home/yunqi/DARD-Nav/recovery_overnight_20261220_002`。

## 查看

浏览器打开本地 http://127.0.0.1:8766 或 `public_url.txt` 中的 HTTPS 地址。用户名和密码见 `ACCESS.txt`。外网使用临时 Cloudflare 隧道；重启隧道地址可能变化。本机及网络必须保持运行。

```bash
cat ~/nav_ws/runs/recovery_overnight_20261220_002/ACCESS.txt
cat ~/nav_ws/runs/recovery_overnight_20261220_002/public_url.txt
cat ~/nav_ws/runs/recovery_overnight_20261220_002/progress.json
tail -f ~/nav_ws/runs/recovery_overnight_20261220_002/collection.log
```

远程训练进展、完整报告：

```bash
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'cat /home/yunqi/DARD-Nav/recovery_overnight_20261220_002/progress.json'
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'cat /home/yunqi/DARD-Nav/recovery_overnight_20261220_002/OVERNIGHT_REPORT.md'
```

## 执行与协议

- collector.py：固定300条（240训练/60新验证），先10条试采，至少8条数据完整且7条有效恢复才扩展。原始采集工具负责初始化、串行仿真、正常关包与验收，新增运动保持姿态/IMU物理一致。每条最多2次尝试，失败保留。
- collection/events.json：一条完整轨迹一个独立恢复事件，保留原始包和配置。原始包上传服务器并 SHA256 一致后才允许回收本轮新建的本地临时包，不动历史数据。Windows NTFS 因休眠只读，本轮不强制写入。
- search.py/engine.py：旧40训练轨迹内部按组分32/8开发集；原10验证有限统一复核，测试20封存。E0–E6、MLP/GRU/纯Transformer/无交叉注意力，先消融后随机搜索与逐步淘汰，再5种子复核。当前环境无 Optuna，使用允许的备用搜索。新定位器数据独立成队列，不混合旧版。
- 新数据至少20训练+5新验证后启动独立数据队列；每增加40训练事件形成新快照。归一化仅训练子集。所有失败和全部逐轨迹结果保留。
- GPU仅使用0；检测到其他计算任务则等待，不终止他人进程。服务器保留50GiB、本地保留8GiB；磁盘或网络不足时等待/重试，不强制删除历史。单训练异常有限重试，OOM降低batch。
- supervisor.py 每60秒检查本实验GPU进程，异常断开最多每小时重启3次，检查点支持恢复。
- monitor.py 每60秒同步小型报告；dashboard.py只读且要求密码。SSH断开不影响远程训练。本机断网仍可训练已有数据。
- 按最新用户要求持续研究直到停止；2026-12-21 08:00为报告节点，07:30起安排阶段统一复核，不自动关机，不承诺全局最优。
- 达到多种子误差门槛且相对匹配MLP有优势、定位器版本一致才允许启动独立导航探索；未通过则继续离线研究，不冒称导航成功。导航采用外部接口，制动后改规划坐标、重建局部图，控制指令转换回原控制坐标，保持核心滤波器不变。

## 安全停止

```bash
touch ~/nav_ws/runs/recovery_overnight_20261220_002/STOP
```

采集器安全关包，监控器把停止标志传给服务器；远程训练完成当前短训练后退出。网络中断时也可直接停止服务器：

```bash
ssh -A -o HostKeyAlias=192.168.111.182 yunqi@192.168.111.183 'touch /home/yunqi/DARD-Nav/recovery_overnight_20261220_002/STOP'
```

结果以服务器 `OVERNIGHT_REPORT.md`、`best_model.pt`、`best_config.yaml`、`all_trials.csv`、`ablation_results.csv`、`per_trajectory_results.csv`、四张PNG及每组目录为准；同步报告在本地 `remote_reports/`。进度最优值是内部开发集，不能直接与历史10条验证成绩比较。
