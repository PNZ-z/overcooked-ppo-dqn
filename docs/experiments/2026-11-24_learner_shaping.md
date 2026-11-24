# PPO 个人 shaping 对照实验 — 2026-11-24

## 结论

本次单训练种子、约 10 万步的小范围实验未观察到改善。改用学习者个人 shaping 后，最终模型在三种队友条件下的团队 sparse reward 与 v1 相同，且 PPO 在全部 60 局确定性评估中均没有执行 Interact，没有拿取、下锅、取汤或交付行为。

这不支持“仅去掉队友 shaping 就足以让 PPO 学会做菜”的假设。团队 sparse reward 仍然来自双方交付，Greedy 能继续为让路类策略提供回报。但本实验无法单独确定探索、训练预算和奖励设计各自的因果贡献，也不能推广至其他训练种子。

## 唯一实验改动

v1 的训练奖励：

```python
team_sparse_reward + weight * sum(shaped_r_by_agent)
```

实验训练奖励：

```python
team_sparse_reward + weight * shaped_r_by_agent[0]
```

通过新建的 `LearnerShapingEnv` 子类覆盖返回的标量奖励；原始 wrapper 和训练脚本未修改。团队交付奖励、动作、观测、状态转移与终止条件保持一致。

## 实验条件

- 参考模型：`frozen/v1-11-23/final_model.zip`，不继续训练或覆盖。
- 新模型从头训练，训练 seed 0，Greedy 队友，`cramped_room`，每局 400 步。
- 与 v1 相同的 CPU、64×64 MLP、学习率 0.0003、rollout 1024、batch size 64，以及 SB3 默认 PPO 参数。
- shaping 从 1 线性降至 0，衰减预算 100,000 步；请求训练 100,000 步，实际 100,352 步。
- 两个最终模型分别冻结评估。每种队友 20 局，使用同一组 validation seeds 10000–10019，deterministic=True，评估 shaping 为 0。合计 120 局。
- 未使用最终 test seeds，未尝试其他超参数或选择最佳 checkpoint。

## 评估结果

以下为每局平均值，三个条件的 sparse reward 局间标准差均为 0：

| 评估队友 | v1 团队 shaping 得分 | 个人 shaping 得分 | 新模型 Interact 次数 | 新模型交付次数 |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 200 | 200 | 0 | 0 |
| Stay | 0 | 0 | 0 | 0 |
| Random | 0 | 0 | 0 | 0 |

两版在全部评估条件下，学习者个人 shaping、洋葱拿取/下锅、盘子拿取、取汤和交付次数均为 0。Greedy 条件下，两版均由队友平均每局放入 30 个洋葱、交付 10 次，产生全部 200 分。

这里的 20 局是同一训练模型的多次评估，不能当成 20 个独立训练重复；确定性策略和固定起始状态也会使部分场景高度重复。原始烹饪事件只是行为记录，不应单独当作有效合作的完整判据。

## 验证与原文件保护

- 相同 seed 和固定动作序列下，原环境与实验子类的 80 步观测和终止信号一致。
- 其中 9 步存在队友 shaping；两版奖励之差精确等于该步被移除的队友 shaping 分量。
- SB3 `check_env` 通过。
- 训练前后核对 45 个已有文件的 SHA-256，变化列表为空；包括既有代码、文档、v1 权重和结果。检查排除了 `.git/`、`.venv/` 和 `__pycache__/` 环境/缓存目录。
- 本报告和独立实验脚本为新文件，现有 `AGENTS.md`、项目指南及其他源码没有更新。

## 复现与产物

实验入口：`experiments/learner_shaping_ablation.py`。

```powershell
uv run python -B -m experiments.learner_shaping_ablation
```

输出目录：`runs/ppo_learner_shaping_seed0/`。入口拒绝覆盖已有目录，因此本次完成后不能直接用同一路径重复运行。

- `final_model.zip`、`checkpoints/`：新模型权重。
- `config.json`、`training_summary.json`、`train.monitor.csv`：配置、实际步数及训练混合奖励日志。新旧混合奖励口径不同，不直接比较训练曲线数值。
- `v1_team_shaping_evaluation.csv`、`learner_shaping_evaluation.csv`：含分玩家奖励和烹饪事件的逐局结果，各 60 行。
- `comparison.json`：按模型和队友汇总的均值与得分标准差。
- `validation.json`、`existing_files_before.json`、`existing_files_verification.json`：实验正确性与原文件保护记录。

本次先停止在这一项奖励对照，不继续调参或增加训练条件。
