# 当前实现的数学定义与损失函数

审查日期：2026-12-14。以下对应实际代码；不是将标准DDPM公式套到本项目。符号 $\Pi$ 表示可靠方向增益矩阵，与状态协方差 $\Sigma$ 区分。

## 1. 学习对象与坐标系

令 $k$ 为LiDAR定位端点，$R_k\in SO(3)$ 为估计机体到FAST-LIO世界系camera_init的旋转，$\hat v_k^w$ 为估计速度。离线先按每条manifest的固定变换将仿真真值转入同一世界系：

$$
p_{\rm gt}^w=R_0p_{\rm gt}^{\rm sim}+t_0,\qquad
v_{\rm gt}^w=R_0v_{\rm gt}^{\rm sim}.
$$

$R_0,t_0$ 由仿真初始配置定义，不是按测试误差拟合的轨迹配准。当前采集 $R_0=I$，$t_0$ 为初始真实位置的负值，用于与定位起点对齐；真值变换仅用于离线标签/评测。训练标签：

$$
y_k=R_k^T\left(v_{{\rm gt},k}^w-\hat v_k^w\right)\in\mathbb R^3\quad[\mathrm{m/s}].
$$

它是**估计机体系三维速度残差**，不是位置残差、姿态残差或标量弱轴速度。正号表示应加到估计值上。训练标签没有预先弱方向投影。对应 [`prepare.py:48`](../learning_compensation/data/prepare.py#L48) `export`，[`prepare.py:77`](../learning_compensation/data/prepare.py#L77) `prepare`，尤其93行。

## 2. 因果条件序列

对端点 $t_k$，网格 $\tau_i=t_k-(L-1-i)/f$，$i=0,\ldots,L-1$，$L=200$，$f=100$ Hz。IMU和定位分别取时间不晚于 $\tau_i$ 的最新样本；最大陈旧时间分别0.02 s、0.15 s。任何点历史不足则整窗跳过。输入不使用未来插值；真值标签允许用两侧真值插值，最大真值间隔0.03 s。

$$
x_i=\left[
\omega_i^b,\ f_i^b,\ R_i^T\hat v_i^w,
\operatorname{vec}_{\rm row}(R_k^TR_i),
\hat b_{g,i},\hat b_{a,i},R_i^T\hat g_i^w,
\operatorname{vec}_{\rm row}(R_i^T\Pi_i^wR_i),\ q_i,\rho_i
\right]\in\mathbb R^{38}.
$$

其中 $q_i$ 为几何有效性，$\rho_i$ 为scan_ratio。$\omega$ 是rad/s，$f,\hat b_a,\hat g$ 是m/s²，$\hat b_g$ 是rad/s。相对旋转使用端点估计姿态；相对某个历史点虽用了窗口末端信息，但整个窗口在预测时刻均已观测，因此不属于未来泄漏。特征实现 [`features.py:30`](../learning_compensation/data/features.py#L30) `causal_indices` 和37行 `build_window`。

训练集专用均值/标准差：

$$
\tilde x_i=(x_i-\mu_x)\oslash\sigma_x,\qquad
z_\star=(y_k-\mu_y)\oslash\sigma_y,
$$

$$
\sigma_j=\sqrt{\max(\mathbb E[u_j^2]-\mathbb E[u_j]^2,10^{-8})}.
$$

$\mu_x,\sigma_x\in\mathbb R^{38}$；$\mu_y,\sigma_y\in\mathbb R^3$。代码对训练集中重叠窗口的全部时间点计数，属于窗口加权统计；验证/测试不参与。见 [`dataset.py:80`](../learning_compensation/data/dataset.py#L80) `Windows.fit_normalization`。

单向GRU条件编码：

$$
h=\operatorname{GRU}_{\phi}(\tilde x_{0:L-1})_{\rm final}\in\mathbb R^{64}.
$$

其输入38、隐藏64、1层，所有时刻共享权重。按PyTorch GRU约定，$r_i,s_i$ 为reset/update gate：

$$
r_i=\operatorname{sigmoid}(W_{ir}\tilde x_i+b_{ir}+W_{hr}h_{i-1}+b_{hr}),
$$
$$
s_i=\operatorname{sigmoid}(W_{iz}\tilde x_i+b_{iz}+W_{hz}h_{i-1}+b_{hz}),
$$
$$
n_i=\tanh(W_{in}\tilde x_i+b_{in}+r_i\odot(W_{hn}h_{i-1}+b_{hn})),
\quad h_i=(1-s_i)\odot n_i+s_i\odot h_{i-1}.
$$

条件模型近似 $p_\theta(z_\star\mid h)$，对应物理空间 $p_\theta(y_k\mid x_{0:L-1})$。条件仅由上述在线量构成，没有真值位置、真实速度、真实偏置或场景ID。

## 3. 正向扩散：代码索引0到99

T=100；令 $u_j=j/T$，$j=0,\ldots,T$：

$$
c_j=\cos^2\left(\frac{u_j+0.008}{1.008}\frac{\pi}{2}\right),\qquad
\beta_t=\operatorname{clip}\left(1-\frac{c_{t+1}}{c_t},10^{-5},0.999\right),
$$
$$
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{j=0}^{t}\alpha_j,\qquad t=0,\ldots,99.
$$

每个batch元素独立采样 $t\sim\operatorname{Uniform}\{0,\ldots,99\}$、$\epsilon\sim\mathcal N(0,I_3)$，直接构造：

$$
z_t=\sqrt{\bar\alpha_t}\,z_\star+\sqrt{1-\bar\alpha_t}\,\epsilon.
$$

代码的t=0已经含第一次小噪声，不能把 $z_0$ 误写成完全干净的标签。因此本文用 $z_\star$ 代表干净标签。实测 $\bar\alpha_0=0.9993687$，$\bar\alpha_{99}=2.42857\times10^{-7}$。见 [`diffusion.py:21`](../learning_compensation/models/diffusion.py#L21)、33行 `loss`。

## 4. 去噪器与真实训练损失

时间编码为16维：

$$
e(t)=\left[\sin(t\nu_j)_{j=0}^7,\cos(t\nu_j)_{j=0}^7\right],\quad
\nu_j=\exp(-\log(10000)j/7).
$$

$$
\hat z_\star=f_\theta(z_t,h,e(t))
=W_3\operatorname{SiLU}\left(W_2\operatorname{SiLU}(W_1[z_t;h;e(t)]+b_1)+b_2\right)+b_3,
$$

MLP维度83→64→64→3，最终线性层。网络预测**干净残差**，不是 $\epsilon$。

实际唯一主损失：

$$
\mathcal L_{x_0}=\mathbb E_{(X,y),t,\epsilon}
\left[\frac13\|f_\theta(z_t,h,e(t))-z_\star\|_2^2\right].
$$

batch上再求平均，代码 `mse_loss(predicted,target)`，总权重1。对应 [`diffusion.py:28`](../learning_compensation/models/diffusion.py#L28) `clean_prediction`、42行。

| 项目 | 实际情况 |
|---|---|
| 噪声预测MSE $\|\hat\epsilon-\epsilon\|^2$ | **没有** |
| 干净残差重建MSE | **有，唯一训练损失，权重1** |
| 弱方向约束损失 | 没有；推理可选后处理投影 |
| 位移/位置积分损失 | 没有 |
| 时间连续性/物理一致性损失 | 没有 |
| 按退化程度加权 | 没有 |
| 优化器权重衰减 | AdamW默认0.01，与物理残差损失项区分 |

标准化使物理坐标的误差相当于按 $1/\sigma_{y,j}^2$ 加权。该损失可作为速度补偿的合理基线，但逐帧速度残差MSE下降不保证积分后整段位置RMSE下降；有方向一致的小偏差仍会积累。无需为了“创新”立即堆叠损失，先完整验证现有训练结果。

## 5. 实际反向推理：确定性DDIM

[`diffusion.py:44`](../learning_compensation/models/diffusion.py#L44) `predict`。初始 $z_{99}\sim\mathcal N(0,I_3)$，默认seed17；同一次batch所有端点共享同一个3维初始样本，各调用重置同一随机种子。条件不同，输出可以不同，但这不是每帧独立随机采样。

实际步序列：99,88,77,66,55,44,33,22,11,0。每步：

$$
\hat z_\star=f_\theta(z_t,h,e(t)),\qquad
\hat\epsilon_t=\frac{z_t-\sqrt{\bar\alpha_t}\hat z_\star}{\sqrt{1-\bar\alpha_t}},
$$
$$
z_s=\sqrt{\bar\alpha_s}\hat z_\star+\sqrt{1-\bar\alpha_s}\hat\epsilon_t,\qquad s<t.
$$

最后t=0直接返回 $\hat z_\star$，不是返回仍带噪的变量。没有额外反向随机噪声，对应DDIM的 $\eta=0$。DDPM在当前代码中指向前加噪训练框架；**没有另一个DDPM逐步随机反向采样器，也没有标准epsilon参数化的DDPM损失**。改变seed可以生成不同候选，但当前运行时不做多采样平均、不确定性估计或校准。

## 6. 反归一化、弱方向限制与定位补偿

反归一化 [`predictor.py:20`](../learning_compensation/runtime/predictor.py#L20) `Predictor.predict`：

$$
\delta v_k^b=\sigma_y\odot\hat z_\star+\mu_y.
$$

可选weak模式从**未标准化的末端输入**恢复 $\Pi_k^b$，对称化并特征分解：

$$
\Pi_k^b=U\operatorname{diag}(g_1,g_2,g_3)U^T,\qquad
W_k^b=\mathbf1[q_k>0.5]U\operatorname{diag}(1-g_1,1-g_2,1-g_3)U^T,
$$
$$
\delta v_{k,\rm weak}^b=W_k^b\delta v_k^b.
$$

数值增益裁剪到[0,1]，距0/1在 $10^{-6}$ 内的值归端点；超出容差的非法矩阵拒绝。可靠方向 $g_i=1$ 不补偿；弱方向 $g_i=0$ 保留预测；恢复增益逐渐升到1时补偿退出；几何无效输出0。因为使用子空间矩阵，特征向量变号不会翻转修正量。见 [`direction.py:14`](../learning_compensation/runtime/direction.py#L14) `geometry` 和31行 `restrict_body_residual`。

几何检测的增益来自已有在线点云检测（进入阈值0.003、退出阈值0.01，健康连续5帧后允许恢复、每帧增益+0.2），并非按场景区域坐标开关。见 [`geometry.hpp:66`](../src/FAST_LIO/include/degeneracy/geometry.hpp#L66)。默认raw模式不做以上投影，也不会自动退出正常段。

世界系速度叠加：

$$
\delta v_k^w=R_k\delta v_k^b,\qquad
v_{k,\rm comp}^w=\hat v_k^w+\delta v_k^w.
$$

在线只发布 `/learning_compensation/velocity`，消息内容是**补偿后的完整速度**，frame=camera_init，stamp为原扫描时刻。约10Hz新定位端点输出，timer检查50Hz；历史陈旧>0.5s或修正模长>2m/s时拒绝，未实现额外低通和推理完成后的时间陈旧复核。没有将它作为FAST-LIO测量或直接修改滤波器状态。

离线位置评估 [`evaluate.py:11`](../learning_compensation/evaluation/evaluate.py#L11) `integrate_residual`：

$$
\Delta p_0=0,\quad
\Delta p_k=\sum_{i=1}^{k}\frac{\delta v_i^w+\delta v_{i-1}^w}{2}(t_i-t_{i-1}),\quad
p_{k,\rm comp}^w=\hat p_k^w+\Delta p_k.
$$

起点沿用首个有效窗口的原始估计位置，未以真值重新归零。当前属于**离线补偿评估＋在线影子速度输出**。内部ESKF状态更新、补偿协方差建模、交叉相关处理、闭环导航验证、在线补偿位置输出均**尚未实现**。影子输出不改滤波器协方差，不能据此声称融合后协方差一致。
