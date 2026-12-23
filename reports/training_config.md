# 训练机制、当前参数与84GB服务器建议

审查日期：2026-12-14。本次没有启动训练；建议配置仅用于之后正式训练。网络和定位算法保持现状。

## 1. 当前真实训练流程

入口 `./nav.sh learning train --split ... --config ... --output ...`，由 [`learning_compensation/__main__.py:35`](../learning_compensation/__main__.py#L35) 调用 [`training/train.py:13`](../learning_compensation/training/train.py#L13) `train`。

1. 检查训练参数，固定Python/NumPy/Torch种子，开启确定性算法并设置CUBLAS工作区。
2. `load_split`核验文件哈希、轨迹/组别互斥、特征合同和估计器版本。检查测试文件哈希只是完整性核验，不读取测试标签来选模型。
3. 只用训练集 `Windows.fit_normalization` 拟合38维输入、3维标签统计。验证集复用训练统计。
4. `DataLoader`从整轨迹预制窗口读取，训练shuffle=True、验证False，num_workers=0。窗口已经构建，加载器不再按batch切割原始时间流。
5. 一次batch：GRU条件编码→随机扩散步→高斯加噪→预测干净残差→标准化残差MSE→backward→梯度范数裁剪→AdamW更新。
6. 每epoch验证：固定推理seed，执行完整10步DDIM；反归一化误差后计算三维速度RMSE，**不是随机训练步损失，也不是位置RMSE**。
7. `history.jsonl`记录epoch、训练损失、验证速度RMSE；严格优于历史最佳时覆盖本次新输出目录中的best.pt。
8. 测试是单独的 `learning evaluate`命令，不在train内运行；只对test集合离线叠加速度和积分位置修正。当前evaluate是raw补偿；weak对照另由direction-audit实现，不能混称相同评估方式。

源码：[`train.py:25`](../learning_compensation/training/train.py#L25) 数据；44行训练；55行验证；73行保存；[`evaluate.py:30`](../learning_compensation/evaluation/evaluate.py#L30) 独立测试。

## 2. 超参数表

默认来自 [`configs/diffusion.json`](../learning_compensation/configs/diffusion.json)。历史smoke配置相同，仅device=cuda。

| 超参数 | 当前值 | 是否合理 | 建议正式配置/说明 |
|---|---|---|---|
| Batch size | 64 | 可作为基线 | **256**，提升吞吐；OOM则128；不为填满84GB盲目放大 |
| Epochs | 30 | 已有smoke跑通；全量未验证收敛 | **100为上限**，保留验证最优；可先30轮得到正式基线，再决定是否另开100轮 |
| Learning rate | 0.001 | 对当前小网络合理 | **0.001**，暂不随batch线性放大 |
| Optimizer | AdamW | 合理 | 不变 |
| Weight decay | **0.01（PyTorch隐式默认）** | 可用，需论文记录 | 不变；代码没有读取weight_decay配置键，单加JSON字段不会生效 |
| Adam betas / eps | (0.9,0.999) / 1e-8 | 默认 | 不变 |
| 历史窗口长度 | 200点@100Hz | 1.99s历史、较轻量 | 不变 |
| 滑动步长 | 1个定位扫描≈0.1s | 重叠较大但轨迹隔离 | 不变，不按窗口随机划分 |
| 扩散训练步数 | 100 | 小型3维目标可用 | 不变 |
| DDIM推理步数 | 10 | 低开销基线 | 不变，不凭测试集挑步数 |
| GRU隐藏层维度 | 64，1层单向 | 29,699总参数，规模适当 | 不变 |
| 训练随机种子 | 7 | 可复现单次结果 | 首次7；后续独立重复可用17、27，不能择优只报一个 |
| 推理随机种子 | 17 | 固定共同latent | 不变 |
| 学习率调度 | 无 | 不阻碍基线 | 本次不增加 |
| 梯度裁剪 | 总范数1.0 | 有非有限值检查 | 不变 |
| Early stopping | 无 | 不影响best保存 | 当前100轮跑完后仍取best；无需虚构已支持早停 |
| Device | cpu | 可运行但正式训练较慢 | **cuda**；实际本机1050Ti/4GiB，84GB是目标服务器规格 |
| 精度 | FP32 | 小网络足够 | FP32，不必为此实现AMP |
| DataLoader workers | 0，硬编码 | 简单可复现 | 先不修改，确认吞吐后再优化 |
| 模型选择 | 验证集3D速度RMSE最低 | 与位置RMSE目标不完全等价 | 保留现实现；另外报告验证整轨迹位置RMSE，不使用test选择epoch |

**推荐JSON，仅使用代码实际支持的字段：**

```json
{
  "seed": 7,
  "inference_seed": 17,
  "device": "cuda",
  "epochs": 100,
  "batch_size": 256,
  "learning_rate": 0.001,
  "gradient_clip": 1.0,
  "model": {
    "kind": "diffusion",
    "hidden_dim": 64,
    "diffusion_steps": 100,
    "sampling_steps": 10
  }
}
```

该JSON尚未写入原有configs，也未执行。首次正式训练可保持30轮作为与已有版本最接近的基线。100轮是预算上限建议，不是由测试集调出的最优值。84GB显存不会自动带来精度收益，也不需要换大网络。

## 3. 当前支持情况

| 能力 | 现状 |
|---|---|
| CUDA | 支持 `.to(device)`；本次功能验证在CPU执行 |
| 混合精度AMP | **尚未实现** |
| 真正断点续训 | **尚未实现**：无optimizer/RNG/epoch恢复、无last.pt |
| `smoke --resume` | 复用已完成数据，创建新训练attempt；不是优化器续训 |
| 日志 | 控制台＋history.jsonl＋config/normalization/split备份 |
| 最优模型 | best.pt包含权重、统计、窗口/特征合同、估计器锁、split哈希、版本 |
| 数据保护 | 新输出目录拒绝覆盖；同一次训练内部更新自己的best.pt |
| 多GPU/DDP | 尚未实现；该模型无需多GPU |
| 确定性 | 种子、DataLoader generator、确定性算法；跨GPU/软件版本不承诺逐位一致 |
| 测试集隔离 | 训练循环不评估test；独立evaluate匹配checkpoint内split哈希 |
| 不确定性估计 | 尚未实现；固定seed输出不能当置信区间 |

## 4. 正式训练前的常规准备

120条目前是bag＋manifest原始记录，**尚未生成正式批次的x.npy/windows.npz和训练器格式fixed_split.json**。历史905/450/227窗口属于旧5轨迹smoke，不是120条训练集。本次只统计可切窗口数量、建立8窗口审查夹具，没有导出全批数据。

之后由用户授权执行现有 `learning export`→`learning prepare`，输出到新派生目录；再用 `collect.sh make-split`保留固定80/20/20，不用通用随机split重新划分。命令格式真实存在：

```bash
# 这里只说明命令格式，本次没有执行；<...>需换成实际新路径
./nav.sh learning export --recording <某条attempt目录> --output <该条新streams目录>
./nav.sh learning prepare --trajectory <该条streams目录> --output <prepared根目录/run_id>
./collect.sh make-split --root runs/collection_v1 --batch formal \
  --prepared-root <prepared根目录> --output <新的fixed_split.json>
./nav.sh learning train --split <新的fixed_split.json> \
  --config <正式JSON路径> --output <全新的训练结果目录>
```

`make-split`源码 [`data_collection/runner.py:288`](../data_collection/runner.py#L288)，会核验每条验收和身份。不要把上次data_check的“可用轨迹清单JSON”直接传给训练器，它没有训练窗口文件哈希。

新模型必须绑定本批采集时的定位版本/参数：guard_inertial_updates=false、consistent_planes=false。不能把未来改过的定位器直接与此模型混用。数据迁往服务器后split内路径需要按服务器实际prepared路径生成；保留原固定轨迹分组，不改变归属。

## 5. 最少评估要求与论文范围

先以冻结120条训练基线，按相同时间范围报告：3D位置RMSE、弱子空间位置RMSE、末端误差、3D速度RMSE，并保留原始/weak补偿及正常场景结果。默认evaluate中的axial指标是场景参考轴，**不等同在线弱子空间指标**；direction-audit使用在线矩阵定义的弱子空间。

验证速度RMSE选best是当前能力，不能据此宣称整段位置最优。若之后只增加一项评估改进，优先让验证阶段记录整轨迹位置RMSE，而不是立即加复杂损失或换网络。测试轨迹只用于最终报告，不能据此反复挑配置。

当前位置积分评估要求相邻有效窗口间隔不超过0.3s；若有缺口，应明确分段、保持各方法相同初始化，并保留缺口原因，不能静默跨缺口积分。详见总报告实际窗口统计。

在线影子节点尚不构成闭环验证。未来接入最小清单：核对发布的是完整速度而非残差；统一camera_init和时间戳；测量10Hz端点延迟；显式weak模式；避免补偿状态回馈成模型原基线输入造成分布漂移；避免同时修正位置和积分速度导致重复补偿；在设计独立伪测量及交叉相关/协方差处理后再改滤波器；最后才进入EGO闭环。上述接口工作不阻碍当前离线监督训练。
