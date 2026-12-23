"""Automatic final curves and validation-only reports; never reads test data."""
import json
from pathlib import Path
import numpy as np
import torch
from ..models import make_model


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def finalize_run(output, validation, device, config):
    output = Path(output)
    if (output / 'final_summary.json').exists():
        return
    rows = [json.loads(s) for s in (output / 'history.jsonl').read_text().splitlines() if s.strip()]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = [r['epoch'] for r in rows]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    ax[0, 0].plot(epochs, [r['training_loss'] for r in rows])
    ax[0, 0].set_ylabel('Clean residual reconstruction MSE')
    for a, weak, raw, baseline in [
        (ax[0, 1], 'validation_velocity_rmse_mps', 'raw_validation_velocity_rmse_mps', 'velocity_rmse_3d_mps'),
        (ax[0, 2], 'validation_position_rmse_m', 'raw_validation_position_rmse_m', 'position_rmse_3d_m'),
        (ax[1, 0], 'validation_endpoint_error_m', 'raw_validation_endpoint_error_m', 'endpoint_error_mean_m')]:
        a.plot(epochs, [r[weak] for r in rows], label='weak (main)')
        a.plot(epochs, [r[raw] for r in rows], label='raw (ablation)')
        a.axhline(rows[0]['metrics']['baseline'][baseline], color='gray', linestyle='--', label='baseline')
        a.set_ylabel(weak)
        a.legend(fontsize=8)
    ax[1, 1].plot(epochs, [r['epoch_duration_s'] for r in rows])
    ax[1, 1].set_ylabel('Epoch duration / s')
    ax[1, 2].plot(epochs, [r['gpu_peak_allocated_mib'] for r in rows])
    ax[1, 2].set_ylabel('Peak torch allocated GPU memory / MiB')
    for a in ax.flat:
        a.set_xlabel('Epoch'); a.grid(True, alpha=.3)
    fig.savefig(output / 'training_curves.png', dpi=160)
    plt.close(fig)
    reports = {}
    for criterion in ('velocity', 'position'):
        ckpt = torch.load(output / ('best_' + criterion + '.pt'), map_location=device, weights_only=True)
        model = make_model(ckpt['model_config'], len(ckpt['feature_names'])).to(device)
        model.load_state_dict(ckpt['state_dict'], strict=True)
        base = 'validation_best_' + criterion
        destination = output / base
        attempt = 1
        while destination.exists():
            attempt += 1
            destination = output / (base + '_attempt_%02d' % attempt)
        report = validation.evaluate(model, ckpt['normalization'], device, config['batch_size'],
            ckpt['inference_seed'], output=destination)
        report.update(selected_epoch=ckpt['epoch'], checkpoint='best_' + criterion + '.pt')
        save_json(destination / 'metrics.json', report)
        reports[criterion] = dict(epoch=ckpt['epoch'], metrics=report['metrics'], artifacts=str(destination))
        if criterion == 'position':
            for i, row in enumerate(report['trajectories']):
                with np.load(destination / ('%02d.npz' % i), allow_pickle=False) as d:
                    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
                    for variant in ('baseline', 'raw', 'weak'):
                        axes[0].plot(d['t'], np.linalg.norm(d[variant+'_position']-d['truth_position'],axis=1), label=variant)
                        axes[1].plot(d['t'], np.linalg.norm(d[variant+'_velocity']-d['truth_velocity'],axis=1), label=variant)
                    axes[0].set_title(row['trajectory_id']+' / validation')
                    axes[0].set_ylabel('3D position error / m'); axes[1].set_ylabel('3D velocity error / (m/s)')
                    axes[1].set_xlabel('Trajectory time / s')
                    for a in axes:a.grid(True,alpha=.3);a.legend()
                    fig.savefig(destination / ('%02d.png' % i),dpi=130);plt.close(fig)
        del model
    summary = dict(completed_epochs=rows[-1]['epoch'], primary_mode='weak', best=reports,
        test_evaluated=False, normalization_source='training split only',
        limitations='Offline velocity overlay and independent trajectory integration; no filter fusion or navigation claim.')
    save_json(output / 'final_summary.json', summary)
    lines = ['# 第一轮正式训练：验证集结果', '', '仅使用验证集选择模型；测试集未评估。主方法weak，raw为同权重输出消融。', '',
             '| 选择依据 | Epoch | 模式 | 3D位置RMSE m | 3D速度RMSE m/s | 平均末端误差 m |', '|---|---:|---|---:|---:|---:|']
    for criterion, result in reports.items():
        for variant, metrics in result['metrics'].items():
            lines.append('| %s | %d | %s | %.6f | %.6f | %.6f |' % (criterion,result['epoch'],variant,
                metrics['position_rmse_3d_m'],metrics['velocity_rmse_3d_mps'],metrics['endpoint_error_mean_m']))
    lines += ['', '位置指标以每条轨迹原始定位位置为积分起点，独立积分后汇总平方误差；不拼接轨迹、不用真值重置起点。',
              '速度训练标签、网络和干净残差MSE未改。weak限制为已有推理后处理，不是新增训练损失。',
              'last.pt含优化器、Python/NumPy/Torch/CUDA及DataLoader随机状态，恢复边界是最近完成的epoch。',
              '结果为离线补偿评估，尚不代表滤波融合或闭环导航成功率。']
    (output / 'VALIDATION_SUMMARY.md').write_text('\n'.join(lines)+'\n')
