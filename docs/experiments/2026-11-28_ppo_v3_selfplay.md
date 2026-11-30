# PPO v3 自博弈与 Greedy 微调 — 2026-11-28

## 实验设置

在 `cramped_room` 上从 seed 0 开始训练，两阶段各请求 100,000 环境步。第一阶段两名厨师共享同一 PPO 策略，从各自视角选动作，每个厨房步产生两条训练样本。第一阶段权重先冻结评估，再加载同一权重和优化器状态，用固定 Greedy 控制玩家 1 微调。第二阶段只有玩家 0 的经验用于更新 PPO，每个厨房步产生一条训练样本。

观测、动作、400 步回合和共享团队交付奖励沿用 v2。保留团队事件 shaping，将衰减窗口延长到累计 200,000 环境步，使第二阶段开始时仍有约一半权重。熵系数继续使用 300,000 环境步内 `0.2 → 0.1` 的调度。阶段切换时两项调度都按累计环境步继续。

先后两个冻结权重均使用确定性动作，按相同的种子 `10000–10019` 分别配对 Greedy、Stay 和 Random，每组 20 局，只比较 sparse reward。第一阶段额外测 PPO 与同一权重的 PPO 配对，以及同图双 Greedy 基线。有效贡献沿用 v2 的定义，记录至少一次下锅、取汤或交付事件的局数。

## 结果

| 冻结权重 | 队友 | 平均团队交付分 | 平均 PPO 个人交付分 | 有效贡献局数 |
| --- | --- | ---: | ---: | ---: |
| 自博弈后 | 同一 PPO | 0 | 0 | 0/20 |
| 自博弈后 | 直接换 Greedy | 20 | 9 | 20/20 |
| 自博弈后 | Stay | 0 | 0 | 20/20 |
| 自博弈后 | Random | 23 | 23 | 20/20 |
| Greedy 微调后 | Greedy | 191 | 0 | 20/20 |
| Greedy 微调后 | Stay | 0 | 0 | 0/20 |
| Greedy 微调后 | Random | 1 | 1 | 18/20 |

双 Greedy 的均分为 180，局间标准差 6.32。微调后的 PPO + Greedy 均分为 191，局间标准差 56.03，描述性验收通过。PPO 自己平均每局下锅 8.75 次，交付分由 Greedy 获得。自博弈后直接搭配 Greedy 时，PPO 平均下锅 2.10 次，并有 6/20 局亲自取得交付分。

微调后的冻结策略从 Greedy 换成 Stay 掉 191 分，换成 Random 掉 190 分。Random 的绝对得分也由微调前的 23 降到 1，只有 1/20 局得分。Stay 条件两阶段均未出餐，微调前平均能下锅 1 次，微调后没有有效事件。

自博弈后的冻结权重用同一策略控制两名厨师时，确定性选动作得 0 分。补充用同一权重按动作概率采样，20 局平均 22 分，15 局有交付得分。这个结果记录在 `selfplay/sampled_self_pair.json`，与确定性主评估分开。

本次是单训练种子验证。前后对比反映了这次整个 Greedy 微调阶段的变化。与 v2 直接比较时，v3 有更多环境步、学习样本以及不同的 shaping 窗口。需要同预算和调度的从头 Greedy 对照，才能进一步归因到自博弈预训练。

## 可复现产物

两阶段各运行了 100,352 环境步，累计 200,704 环境步。自博弈阶段生成 200,704 条学习样本，Greedy 阶段生成 100,352 条。两阶段最终熵系数分别为 0.16655 和 0.13310。已核对微调配置的父权重 SHA-256，并核对微调开始时间晚于直接换队友评估。

```powershell
uv run python -B -m src.ppov3 selfplay
uv run python -B -m src.ppov3 evaluate-selfplay
uv run python -B -m src.ppov3 finetune
uv run python -B -m src.ppov3 evaluate-final
uv run python -B -m src.ppov3 archive
uv run python -B visualization/ppo_v3_selfplay.py --teammate greedy
uv run python -B visualization/ppo_v3_greedy.py
```

运行目录 `runs/ppo_v3_seed0/`，封存目录 `frozen/v3-11-28/`。每阶段分别保存训练日志、逐局验证、汇总和验收结果。两个模型各有原生可视化入口，自博弈查看器也支持同一 PPO 控制双方。9 项测试通过。
