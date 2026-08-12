"""实验日志：Markdown 完整模板 + CSV manifest。"""

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml


MANIFEST_FIELDS = [
    'experiment_id', 'one_sentence_goal', 'experiment_date', 'experimenter',
    'hardware', 'framework_version', 'repository', 'git_commit', 'git_branch',
    'source_sha256', 'source_files',
    'hypothesis', 'expected_results', 'mismatch_reasons', 'config_yaml',
    'run_command', 'resume_checkpoint', 'training_duration_sec',
    'peak_gpu_memory_mb', 'final_training_loss', 'fid_results',
    'visualization_paths', 'baseline_comparison', 'conclusion_status',
    'conclusion_summary', 'phenomena', 'failure_records', 'next_steps',
    'future_reminder', 'checklist_config_saved', 'checklist_commit_recorded',
    'checklist_loss_curve_saved', 'checklist_sample_grid_saved',
    'checklist_wandb_linked', 'checklist_failure_recorded',
    'checklist_baseline_completed',
]


def _text(value: Any, default: str = '待填写') -> str:
    if value is None or value == '':
        return default
    if isinstance(value, (list, tuple)):
        return '\n'.join(f'- {item}' for item in value)
    return str(value)


def _write_manifest(path: Path, row: Dict[str, Any]):
    normalized = {field: row.get(field, '') for field in MANIFEST_FIELDS}
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerow(normalized)


def _read_manifest(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return next(csv.DictReader(f), {})


def update_manifest(path: Path, updates: Dict[str, Any]):
    row = _read_manifest(path)
    row.update(updates)
    _write_manifest(path, row)


def _replace_auto_block(text: str, name: str, content: str) -> str:
    start = f'<!-- AUTO_{name}_START -->'
    end = f'<!-- AUTO_{name}_END -->'
    replacement = f'{start}\n{content.rstrip()}\n{end}'
    if start not in text or end not in text:
        return text + '\n\n' + replacement + '\n'
    before, remainder = text.split(start, 1)
    _, after = remainder.split(end, 1)
    return before + replacement + after


def initialize_experiment_artifacts(
    output_dir: Path,
    cfg: Dict[str, Any],
    environment: Dict[str, Any],
    run_command: str,
    resume_checkpoint: str = None,
):
    """在训练开始前创建日志；恢复训练时不会覆盖人工填写内容。"""
    log_path = output_dir / 'experiment_log.md'
    manifest_path = output_dir / 'experiment_manifest.csv'
    experiment = cfg.get('experiment', {})
    experiment_id = experiment.get('id', output_dir.name)
    goal = _text(experiment.get('goal'))
    hypothesis = _text(experiment.get('hypothesis'))
    expected = _text(experiment.get('expected_results'))
    mismatch = _text(experiment.get('mismatch_reasons'))
    next_steps = _text(experiment.get('next_steps'))
    experimenter = _text(experiment.get('experimenter'))
    config_yaml = yaml.safe_dump(
        cfg, allow_unicode=True, sort_keys=False, default_flow_style=False
    )

    if not manifest_path.exists():
        _write_manifest(manifest_path, {
            'experiment_id': experiment_id,
            'one_sentence_goal': goal,
            'experiment_date': environment.get('created_at', ''),
            'experimenter': experimenter,
            'hardware': environment.get('gpu') or environment.get('device'),
            'framework_version': (
                f"PyTorch {environment.get('torch')}, "
                f"CUDA {environment.get('cuda_runtime')}, "
                f"cuDNN {environment.get('cudnn')}"
            ),
            'repository': environment.get('git_remote') or '待填写',
            'git_commit': environment.get('git_commit') or '待填写',
            'git_branch': environment.get('git_branch') or '待填写',
            'source_sha256': environment.get('source_sha256') or '待填写',
            'source_files': '\n'.join(environment.get('source_files') or []),
            'hypothesis': hypothesis,
            'expected_results': expected,
            'mismatch_reasons': mismatch,
            'config_yaml': config_yaml,
            'run_command': run_command,
            'resume_checkpoint': resume_checkpoint or '',
            'training_duration_sec': '',
            'peak_gpu_memory_mb': '',
            'final_training_loss': '',
            'fid_results': '待评估',
            'visualization_paths': 'loss_curve.png\nsamples_final.png',
            'baseline_comparison': '待填写',
            'conclusion_status': '待填写：成立/不成立/部分成立',
            'conclusion_summary': '待填写',
            'phenomena': '待填写',
            'failure_records': '待填写，至少一条真实记录',
            'next_steps': next_steps,
            'future_reminder': '待填写',
            'checklist_config_saved': True,
            'checklist_commit_recorded': bool(environment.get('git_commit')),
            'checklist_loss_curve_saved': False,
            'checklist_sample_grid_saved': False,
            'checklist_wandb_linked': bool(cfg.get('wandb', {}).get('enabled', False)),
            'checklist_failure_recorded': False,
            'checklist_baseline_completed': False,
        })

    if log_path.exists():
        return

    log = f"""# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`{experiment_id}`

## 一句话目标

> {goal}

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | {environment.get('created_at', '待填写')} |
| 实验者 | {experimenter} |
| 硬件 | {environment.get('gpu') or environment.get('device', '待填写')} |
| 框架版本 | PyTorch {environment.get('torch')}, CUDA {environment.get('cuda_runtime')}, cuDNN {environment.get('cudnn')} |
| 平台 | {environment.get('platform', '待填写')} |
| 仓库 | {environment.get('git_remote') or '待填写'} |
| Git commit | `{environment.get('git_commit') or '待填写'}` |
| Git 分支 | `{environment.get('git_branch') or '待填写'}` |
| Git tracked worktree | `{_text(environment.get('git_tracked_dirty'), '未知')}`（False 表示干净） |
| 实际源码 SHA-256 | `{environment.get('source_sha256') or '待填写'}`（FileZilla 工作流以此为准） |

---

## 2. 假设与预期

> 必须在查看正式实验结果前确认这些内容。

**假设**：

{hypothesis}

**预期结果**：

{expected}

**如果与预期不符可能的原因**：

{mismatch}

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
{config_yaml.rstrip()}
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
{run_command}
```

恢复来源：`{resume_checkpoint or '无（从头训练）'}`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练状态 | 进行中 | 自动更新 |
| FID | 待评估 | 使用固定评估协议 |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
FID 结果尚未计算。
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`
- 周期样本位于 `samples/`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| baseline | 待填写 | 待填写 | 待填写 |
| 本次实验 | 待填写 | 自动记录 | |

---

## 6. 结论

### 6.1 假设是否成立

待填写：✅ 假设成立 / ❌ 假设不成立 / 🟡 部分成立

**简短说明**：待填写。

### 6.2 现象记录

- 待填写观察到但与预期无关的现象。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：待填写

- **现象**：待填写
- **猜测原因**：待填写
- **验证过程**：待填写
- **最终方法**：待填写
- **耗时**：待填写
- **教训**：待填写

---

## 8. 下一步计划

{next_steps}

---

## 9. 给未来自己的提醒

> 待填写本次实验最值得记住的一件事。

---

## 10. 提交清单（自检）

- [x] 配置文件已保存到本次 run 的 `config.yaml`
- [{'x' if environment.get('git_commit') else ' '}] Git commit hash 已记录
- [ ] 训练曲线图已保存（训练结束后自动生成）
- [ ] 至少 1 张样本网格图已保存（训练结束后自动生成）
- [{'x' if cfg.get('wandb', {}).get('enabled', False) else ' '}] WandB run 链接已附上（未启用可注明 N/A）
- [ ] 失败记录至少 1 条（人工填写）
- [ ] 与 baseline 对比表已填写（人工填写）

<!-- AUTO_FINAL_STATUS_START -->
训练尚未结束。
<!-- AUTO_FINAL_STATUS_END -->
"""
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(log)


def finalize_training_artifacts(
    output_dir: Path,
    duration_sec: float,
    peak_gpu_memory_mb: float,
    final_training_loss: float,
):
    manifest_path = output_dir / 'experiment_manifest.csv'
    log_path = output_dir / 'experiment_log.md'
    update_manifest(manifest_path, {
        'training_duration_sec': duration_sec,
        'peak_gpu_memory_mb': peak_gpu_memory_mb,
        'final_training_loss': final_training_loss,
        'visualization_paths': 'loss_curve.png\nsamples_final.png\nsamples/',
        'checklist_loss_curve_saved': (output_dir / 'loss_curve.png').exists(),
        'checklist_sample_grid_saved': (output_dir / 'samples_final.png').exists(),
    })
    if not log_path.exists():
        return
    text = log_path.read_text(encoding='utf-8')
    results = f"""| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | {duration_sec / 3600:.3f} h | 自动记录 |
| 显存峰值 | {peak_gpu_memory_mb:.1f} MiB | `max_memory_allocated` |
| 最终 epoch mean loss | {final_training_loss:.6f} | 以 `epoch_metrics.csv` 为准 |
| FID | 待评估 | 使用固定评估协议 |"""
    text = _replace_auto_block(text, 'TRAINING_RESULTS', results)
    loss_curve_checked = 'x' if (output_dir / 'loss_curve.png').exists() else ' '
    sample_grid_checked = 'x' if (output_dir / 'samples_final.png').exists() else ' '
    text = text.replace(
        '- [ ] 训练曲线图已保存（训练结束后自动生成）',
        f'- [{loss_curve_checked}] 训练曲线图已保存（训练结束后自动生成）',
    )
    text = text.replace(
        '- [ ] 至少 1 张样本网格图已保存（训练结束后自动生成）',
        f'- [{sample_grid_checked}] 至少 1 张样本网格图已保存（训练结束后自动生成）',
    )
    status = """自动交付物状态：

- [{}] `loss_curve.png`
- [{}] `samples_final.png`
- [x] `metrics.csv` 与 `epoch_metrics.csv`
- [x] `environment.json` 与 `experiment_manifest.csv`

    请人工填写假设结论、现象、失败记录、baseline 对比和未来提醒。""".format(
        loss_curve_checked,
        sample_grid_checked,
    )
    text = _replace_auto_block(text, 'FINAL_STATUS', status)
    log_path.write_text(text, encoding='utf-8')


def record_fid_artifact(
    output_dir: Path,
    fid: float,
    num_samples: int,
    weight_type: str,
    sample_seed: int,
    sampler: str,
):
    manifest_path = output_dir / 'experiment_manifest.csv'
    log_path = output_dir / 'experiment_log.md'
    row = _read_manifest(manifest_path)
    entry = (
        f"FID-{num_samples} {weight_type}, sampler={sampler}, "
        f"sample_seed={sample_seed}: {fid:.4f}"
    )
    old = row.get('fid_results', '')
    if old in ('', '待评估'):
        combined = entry
    elif entry in old:
        combined = old
    else:
        combined = old + '\n' + entry
    update_manifest(manifest_path, {'fid_results': combined})

    if log_path.exists():
        text = log_path.read_text(encoding='utf-8')
        fid_lines = '\n'.join(f'- {line}' for line in combined.splitlines())
        text = _replace_auto_block(text, 'FID_RESULTS', fid_lines)
        log_path.write_text(text, encoding='utf-8')
