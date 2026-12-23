# Windows 分区上的采集数据

当前按用户指定使用：

`/media/butterfly/软件/第二篇小论文相关数据/采集数据`

分区 `/dev/sda3`，NTFS，卷标“软件”，UUID `30F4B581F4B54A3C`。
`collect_windows.sh` 按 UUID 找到挂载点后定位上述相对目录。源码、ROS 编译目录与
Python 环境仍在 Ubuntu，没有修改 `/etc/fstab`。

未挂载时仅尝试 `udisksctl mount --options rw,norecover --no-user-interaction`。
挂载失败、只读、目录缺失时停止，不会回退到 Ubuntu 分区写入数据。
不强制修复，不删除 Windows 休眠文件。

```bash
cd ~/nav_ws
# 不启动仿真：核对冻结版本、已完成记录的哈希及剩余任务的空间预算
./collect_windows.sh check
# 不启动仿真：查看正式120条计划
./collect_windows.sh plan --batch formal
# 查看进度或安全停止
./collect_windows.sh status
./collect_windows.sh stop
```

当前目标分区剩余约215 GiB，已完成12条，剩108条；当前保守预算约139.6 GiB，
空间充足。采集前运行 check 会重新核验版本、记录哈希和可用空间。
以下为实际采集命令，本次路径调整没有执行：

```bash
./collect_windows.sh run --batch formal --resume
# 或后台运行，日志同样写入指定数据目录
nohup ./collect_windows.sh run --batch formal --resume >> runs/collection_v1/formal_console.log 2>&1 < /dev/null &
```

`runs/collection_v1` 指向当前指定目录。同分区重命名前后校验记录为
`chinese_path_verification_20261210.json`。此前第二次迁移报告为
`user_path_migration_verification_20261210.json`，逐个普通文件核对复制前、复制后及
源文件再次读取的 SHA-256；符号链接内容保持一致。历史报告和日志中的旧绝对路径
作为证据保留，新任务会生成当前路径。历史 ROS 日志 latest 链接仍指向最初的
Ubuntu 原始目录，具体日志文件均已复制，验收和训练不依赖这些便捷链接。

原副本均未删除：

- `/var/tmp/butterfly_nav_collection_v1`
- `/media/butterfly/岳镇渊/研三/小论文/第二篇小论文/采集数据`

旧路径 `/media/butterfly/软件/UAV_Datasets/collection_v1` 保留为指向当前目录的链接。

`runs/collection_v1_before_windows` 保留第一处原始目录链接。
首次迁移报告 `windows_migration_verification_20261210.json` 和
`windows_storage_ready_20261210.json` 描述的是首次迁移时的路径；当前检查以 check 输出为准。

若出现 Windows 休眠、快速启动或不干净卸载提示，停止，不使用 force、
remove_hiberfile 或 ntfsfix。进入 Windows，保存工作，在管理员终端执行
`powercfg /h off`，或在电源选项关闭“启用快速启动”，再执行
`shutdown /s /t 0` 完全关机，随后返回 Ubuntu。
