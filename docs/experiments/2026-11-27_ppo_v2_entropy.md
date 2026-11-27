# PPO v2 非零熵奖励实验 — 2026-11-27

## 结论

实施、训练、评估、封存与原生可视化已完成，但本轮模型未通过预先确认的两项验收。v2 + Greedy 的平均 sparse reward 为 179，未超过 Greedy + Greedy 的 180；20 局中有效贡献局数为 0，未达到 16 局要求。Stay 和 Random 队友下仍为 0 分。

这是一个训练 seed、100,352 步预算下的 validation 结果，不能推广为非零熵奖励在所有设置中都无效。本次没有继续训练、修改参数或根据结果更换验收标准。

## 已确认的参数

| 参数 | 值 |
| --- | --- |
| 训练队友 / 布局 | Greedy / cramped_room |
| 学习者位置 / 每局长度 | 玩家 0 / 400 步 |
| 输入 / 动作 | 97 维结构化观测 / 六种原始动作 |
| 网络 | Actor、Critic 各 64×64 Tanh MLP，共 21,319 个参数 |
| seed / 设备 | 0 / CPU |
| 请求 / 实际交互步数 | 100,000 / 100,352 |
| 优化 epoch 数累计 | 980，98 个 rollout、每批 10 轮 |
| 学习率 / gamma / GAE lambda | 0.0003 / 0.99 / 0.95 |
| rollout / batch / clip | 1024 / 64 / 0.2 |
| shaping | 团队事件 shaping，权重从 1 在 100,000 步内降到 0 |
| 熵系数 | 从 0.2 在 300,000 步内线性降到 0.1，之后保持 0.1 |
| 本次最终熵系数 | 0.16654933333333333 |

与 v1 的计划内算法改动只有熵系数调度；新增的环境子类仅在 info 中捕获终局事件，不改变奖励或状态转移。熵奖励参与 PPO 损失，不加入交付分数。沿用上游的系数和调度，不代表复现旧 RLlib 的网络、损失尺度或完整训练配置。

上游参考：[ppo_rllib_client.py](https://github.com/HumanCompatibleAI/overcooked_ai/blob/739950a079cdaed5a44fcc662efc40244c205d06/src/human_aware_rl/ppo/ppo_rllib_client.py)。

## 统一评估

使用 `cramped_room`、400 步和 validation seeds 10000–10019，每个组合 20 局。PPO 均使用冻结最终模型、deterministic=True、shaping=0。Greedy+Greedy 保留 `src/baseline/run_greedy.py` 的 AgentPair rollout，改为按同一列表逐局设置 seed。总计 140 局，不使用最终 test seeds。

| 模型 | 队友 | 平均 sparse reward | 局间标准差 | 有效贡献局数 |
| --- | --- | ---: | ---: | ---: |
| Greedy | Greedy | 180 | 6.325 | 20/20 |
| PPO v1 | Greedy | 200 | 0 | 0/20 |
| PPO v1 | Stay | 0 | 0 | 0/20 |
| PPO v1 | Random | 0 | 0 | 0/20 |
| PPO v2 | Greedy | 179 | 4.359 | 0/20 |
| PPO v2 | Stay | 0 | 0 | 0/20 |
| PPO v2 | Random | 0 | 0 | 0/20 |

有效贡献局定义：学习者至少发生一次成功下锅、取汤或交付。验收同时要求团队平均交付奖励严格超过 Greedy+Greedy、有效贡献局数至少 16/20；结果见 `assessment.json`，`passed=false`。

v2 + Greedy 平均每局执行 51.35 次 Interact，但拿洋葱、下锅、拿盘、取汤和交付事件均为 0，全部交付奖励由 Greedy 产生。v2 + Random 每局平均拿洋葱 6 次、拿盘 0.75 次，但没有下锅、取汤或交付；不能据此认定模型掌握做菜。179 与 180 的差异仅是这次评估的数值结果，不作为跨种子的统计结论。

## 训练过程诊断

`training_episodes.csv` 含 250 个完整训练局，学习者累计下锅 59 次、取汤 128 次、交付 41 次。剩余 352 步未组成完整一局，因此不计入这三个终局事件总数。

`training_rollouts.csv` 含 98 个 rollout，记录六动作频次、双方原始奖励、实际用于优化的熵系数，以及采样负对数概率均值。最后一个 rollout 的熵估计为 1.71024，仍接近六动作均匀分布的最大熵 ln(6)≈1.79176。

训练中的随机采样确实出现了有效操作，但最终确定性策略没有稳定保留有效烹饪行为。当前数据支持“保持探索不等于学会有效流程”；具体是否需要不同熵强度、更多训练或奖励调整，仍需另行确认实验，不能由本轮直接确定。

## 验证与文件保护

- 共 7 项 unittest 通过，包括原 wrapper 的 4 项检查及新增的熵调度边界、调度实际进入优化器、终局事件跨自动 reset 保留、双条件验收检查。
- 封存模型通过 SB3 加载验证；归档中六个文件逐一核对 SHA-256。
- v1 原始/封存权重以及个人 shaping 版权重的训练前后哈希一致。
- 两个 v2 可视化入口均完成 MP4 导出检查：各 401 帧、10 fps、40.1 秒，已逐帧解码并检查实际渲染画面。
- 这是未提交的 v2 实现；训练配置记录了仓库基线 commit 与当时工作区状态，不能仅依靠基线 commit 重现本次代码。

## 运行入口与产物

```powershell
uv run python -B -m unittest discover -s tests -p 'test_*.py'
uv run python -B -m src.ppov2.train
uv run python -B -m src.ppov2.evaluate
uv run python -B -m src.ppov2.archive
uv run python -B visualization/ppo_v2_greedy.py
uv run python -B visualization/ppo_v2.py
```

从仓库根目录执行。训练、评估和封存拒绝覆盖已有产物，因此不能直接用默认目录重跑本轮命令。

- 代码：`src/ppov2/train.py`、`evaluate.py`、`archive.py`。
- 训练与诊断：`runs/ppo_v2_seed0/`，含配置、权重、四个 checkpoint、逐局和逐 rollout 日志。
- 评估：同目录的 `evaluation.csv`、`comparison.json`、`assessment.json`。
- 封存：`frozen/v2-11-27/`，保留失败验收结果，不标记为成功模型。
- 原生动画：同目录外的训练产物目录中，`ppo_v2_greedy.mp4`、`ppo_v2_stay.mp4`。
- 对应可视化入口放在 `visualization/`，该目录只包含 `.py` 文件。
