# 本机实时采集页面

访问 `http://127.0.0.1:8766`，每3秒刷新。只用 Python 标准库，页面和采集互相独立。
读取冻结清单、进程身份、每次尝试的封存标记和验收报告，显示全部120条轨迹；
不会把试采留下的 progress.json 总数12误当成正式批次总数。
页面不读写 bag 内容、不运行仿真、不调用模型或 API，也不重复扫描大文件校验和。
显示可训练标志与原始定位RMSE，不能将“已完成”当作定位误差小。

重启页面服务（确认端口未占用）：

```bash
cd ~/nav_ws
nohup python3 collection_dashboard/server.py --root runs/collection_v1 --port 8766 >> runs/collection_v1/dashboard.log 2>&1 < /dev/null &
```

采集操作仍用 `./collect_windows.sh status` 和 `./collect_windows.sh stop`。
关闭页面不停止采集。服务仅监听本机，页面失去连接时会显示错误并保留上一次结果。
剩余时间基于计划时长粗略估算，未包含未来重试；场景与集合筛选不会改变采集清单。
