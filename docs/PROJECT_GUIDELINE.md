# 项目实施与实验指南

本文件是后续开发的持续维护记录。每次修改接口、实验约定或完成验证后，更新对应内容和待办；不得把计划写成已完成结果。
依据：`docs/Project Proposal for CS 175.md`。当前忽略成员分工，按依赖顺序推进。

截至 2026-11-29 的训练预算、PPO 结果与 DQN 待办见 [项目阶段成果](experiments/2026-11-29_ppo_results_summary.md)。2026-12-01 已完成示范辅助 Double DQN 的三训练种子实验、原有开局配对验证、冻结后 20000–20049 标准开局测试及未训练慢 Greedy 的队友更换测试。该训练条件单列于 [DQN 协作实验](experiments/dqn/coordination.md)；同观测、同预算的算法比较仍待完成。

## 目标与执行顺序

比较 PPO 与 DQN 在 Overcooked-AI 中的合作表现，以及固定训练队友换成其他策略后表现的变化。

1. 完善并验证单智能体 Gymnasium wrapper。
2. 接通 PPO，先完成短程训练、保存、重新加载和评估，再开展 100,000 步试验。
3. 在相同 wrapper、观测和奖励约定下实现 DQN。
4. 完成多个训练种子的正式训练、奖励消融及队友变化 robustness 测试；视结果扩展到每次 1–3 million steps。

## PPO v2 开发约定

PPO v2 的后续开发统一放在 `src/ppov2/`，与 v1 实现分开。继续沿用现有 `runs/` 保存训练产物、`frozen/` 封存版本、`visualization/` 保存对应模型的可视化 Python 入口；不要覆盖 v1 权重。

2026-11-27 已确认并实现第一轮 v2：保持 v1 的团队 shaping、Greedy 队友、64×64 Tanh MLP、seed 0 和 100,000 步预算，只新增上游熵系数调度 `0.2 → 0.1 / 300,000 步`。学习率 0.0003、gamma 0.99、GAE lambda 0.95、rollout 1024、batch 64、每批优化 10 轮、clip 0.2；shaping 仍在 100,000 步内降至 0。

入口依次为 `python -B -m src.ppov2.train`、`python -B -m src.ppov2.evaluate`、`python -B -m src.ppov2.archive`。训练目录 `runs/ppo_v2_seed0/`，封存目录 `frozen/v2-11-27/`；可视化入口为 `visualization/ppo_v2.py` 和 `visualization/ppo_v2_greedy.py`。命令均从仓库根目录执行。

训练日志逐局记录双方有效事件和奖励，逐 rollout 记录动作频次、熵系数及采样负对数概率的均值（熵估计，并非精确熵）。最终在 validation seeds 10000–10019 上比较 v2、v1 和 Greedy+Greedy。验收要求 PPO+Greedy 平均 sparse reward 严格超过 Greedy+Greedy，且至少 16/20 局有 PPO 自己的下锅、取汤或交付。两项都通过才标记通过；不达标时记录失败，不自行追加调参。

本轮已完成 100,352 步训练、评估、封存和可视化验证，验收未通过：v2+Greedy 平均 179 分，Greedy+Greedy 为 180，v1+Greedy 为 200；v2 的有效贡献局数为 0/20，Stay/Random 下均为 0 分。最终熵系数 0.166549。详细配置、训练事件与局限见 [PPO v2 实验报告](experiments/2026-11-27_ppo_v2_entropy.md)。当前停止在该轮结果，没有自动追加调参。

v2.5 在相同训练设置下把地图换为 `asymmetric_advantages`。该轮已经评估并封存。PPO + Greedy 得 140 分，双 Greedy 得 240 分，有效贡献 0/20 局。训练中的下锅次数增加，但最终策略与 Greedy 搭档时没有执行 Interact。详见 [v2.5 布局实验报告](experiments/2026-11-27_ppo_v2_5_layout.md)。

## PPO v3 自博弈与微调

v3 在 `cramped_room` 先做共享策略自博弈，冻结后直接换 Greedy 等队友做验证，再从同一权重开始固定 Greedy 微调。两阶段各实际运行 100,352 环境步。微调后 PPO + Greedy 从 20 分升到 191 分，超过同图双 Greedy 的 180 分，PPO 20/20 局有效贡献，平均下锅 8.75 次。换成 Stay 和 Random 仍分别只有 0、1 分。见 [v3 实验报告](experiments/2026-11-28_ppo_v3_selfplay.md)。

### PPO v3 + Stay 反向课程

从 `frozen/v3-11-28/selfplay/final_model.zip` 恢复自博弈权重和优化器，队友全程 Stay。课程依次从熟汤、锅里已有两颗洋葱、标准空锅开局。后两阶段约四分之一的训练回合从上一级复习。两个辅助阶段在学习者首次交付时结束回合，空厨房阶段保留 400 步。已有熟汤阶段于 16,384 环境步通过，两颗洋葱阶段于 24,576 步通过，未触发手持熟汤的备用阶段。

seed 0 微调 65,536 步后完成确定性验收。标准空厨房由 PPO 独立交付 9 份汤，得 180 分，超过 40 分要求。20 个未用于训练的开局姿势共有 18 局交付，均分 162，高于父模型的 0 分，达到 18/20 要求。这一结果衡量 Stay 条件下的独立做菜能力，保留为单独训练条件。Greedy 训练后换队友的鲁棒性使用原有实验口径。

训练入口为 `uv run python -B -m src.ppov3.stay_curriculum`，逐阶段记录位于 `runs/ppo_v3_stay_curriculum_seed0/curriculum_progress.jsonl`，封存目录为 `frozen/v3-11-28/stay_curriculum/`。运行 `uv run python -B visualization/ppo_v3_stay_curriculum.py` 播放标准空厨房回合。

用这份冻结权重在标准开局配对 Greedy、Stay、Random，各用 20 个 validation seeds（`10000–10019`）。团队均分依次为 43、180、45，PPO 本人交付均分为 34、180、45。逐局结果位于 `runs/ppo_v3_stay_curriculum_seed0/pairing_evaluation.csv`。

### PPO 3.5-rs 出餐堵路惩罚

从反向课程的同一冻结权重和优化器分出两组。固定 Greedy 队友、`cramped_room`、seed 0 和 100,000 步预算，沿用熵系数和事件 shaping 调度。PPO 未端熟汤、队友端熟汤且 PPO 连续站在唯一出餐格时，实验组从第 3 步开始每步扣 0.05 分，对照组扣 0 分。离开格子或不再满足端汤条件时，连续步数清零。

用 `uv run python -B -m src.ppov3.reward_shaping rs` 训练实验组，参数换成 `control` 训练对照组。两组冻结后分别配对 Greedy、Stay、Random，各运行 20 局，比较真实交付分和挡住端汤队友的步数，再用原来的 20 个留出开局复测 Stay。训练输出在 `runs/ppo_v3_5_rs_seed0/`，封存在 `frozen/v3.5-rs-11-28/`。可视化入口为 `visualization/ppo_v3_5_rs.py` 和 `visualization/ppo_v3_5_rs_control.py`。

两组各实际训练 100,352 步。惩罚组在 Greedy、Stay、Random 下的团队均分为 206、0、0，对照组为 200、0、5。配对 Greedy 时，父模型平均堵路 177 步，惩罚组为 4.8 步，对照组为 0 步。两组都没有保留独立做菜能力，20 个留出的 Stay 开局均未交付。单训练种子的这轮对照没有观察到惩罚带来的额外堵路改善。

### PPO 3.5-mix 与 3.5-st 能力保留实验

两组都从反向课程权重继续训练，沿用 PPO 的奖励、熵系数和事件 shaping 调度，堵路惩罚为 0。3.5-mix 每局开场以 70% 概率选择 Greedy、30% 选择 Stay，上限 100,352 步。3.5-st 固定 Greedy，上限 25,600 步，在 1,024、3,072 步及每 5,120 步检查表现。

以 8 个 Greedy 开发种子和 6 个已知 Stay 起点筛选 checkpoint。Stay 标准开局须至少 40 分，6 个开发起点中至少 5 个成功交付。满足 Stay 开发门槛的 checkpoint 以 Greedy 得分排序，Greedy 正式验证均分超过 180 分时可提前结束。选定后再跑每种队友的 20 局标准验证，以及 Stay 的 20 个留出起点。混合训练作为单独实验条件，原固定 Greedy 队友切换对照继续保留。

训练入口为 `uv run python -B -m src.ppov3.fine_tuning mix` 和 `uv run python -B -m src.ppov3.fine_tuning st`。可视化入口分别为 `visualization/ppo_v3_5_mix.py` 和 `visualization/ppo_v3_5_st.py`，封存目录分别为 `frozen/v3.5-mix-11-28/` 与 `frozen/v3.5-st-11-28/`。

seed 0 两组都未同时达标。mix 跑完 100,352 步，实际完成 160 局 Greedy、90 局 Stay，选中 5,120 步的权重。st 跑完 25,600 步，选中 1,024 步的权重。两者在 Greedy、Stay、Random 的最终团队均分分别为 17、180、38 和 19、180、41，Stay 留出起点均为 17/20 局出餐。mix 的 Greedy 开发分最高为 200（71,680 步），st 最高为 180（20,480 步），两个当时的 Stay 标准开局均为 0 分。训练曲线与逐局结果分别在各自运行目录的 `checkpoint_validation.jsonl` 和 `evaluation.csv`。

### PPO 3.5-random 对照

3.5-random 沿用 mix 的父权重、训练设置和评估口径，将每局的 70% Greedy 概率替换为 70% Random，保留 30% Stay。训练 seed 0 的 250 个完整回合与 mix 逐局对应，实际为 160 局 Random、90 局 Stay。Greedy 参与 checkpoint 筛选和冻结评估，训练采样只使用 Random 与 Stay。

选中 92,160 步的权重，Greedy、Stay、Random 团队均分为 119、180、114，Stay 留出起点 20/20 局出餐、均分 144。对比同样跑满 100,352 步的权重，random 为 32、180、128，mix 为 187、0、25。random 的满预算权重在 Stay 留出起点仍为 20/20 局出餐、均分 180，mix 为 0/20。该对照记录的是单个训练种子的结果。

训练入口为 `uv run python -B -m src.ppov3.fine_tuning random --random-probability 0.7`，可视化入口为 `visualization/ppo_v3_5_random.py`。选中权重封存于 `frozen/v3.5-random-11-29/`，两个版本跑满预算的补充评估分别在对应运行目录的 `full_budget_pairings/`。

2026-12-09 起，`src.ppov3`、`src.ppov3.stay_curriculum`、`src.ppov3.fine_tuning` 均接受 `--seed`（默认 0），后两者另接受 `--parent` 指定上一阶段目录；非 0 种子应显式给出 `--run` 和 `--archive`，`fine_tuning` 缺少时直接报错，其余入口的默认路径指向 seed 0 的已有目录，会因目录已存在而拒绝运行。以 seed 0 重跑自博弈已与封存权重逐位一致。补训种子的完整命令见 [最终评估方案](experiments/2026-12-09_final_robustness_protocol.md)。同日完成 seed 1、2 的整条链训练，验证集团队均分分别为 88 / 180 / 133 和 82 / 180 / 101（Greedy / Stay / Random），三个种子的对照见该方案文档。

## Wrapper 约定

- 默认 `cramped_room`，每局 400 步；学习者固定玩家 0，队友固定玩家 1。两者从同一状态选动作，环境每次只推进一步。
- 观测为 upstream structured features 加剩余时间比例，类型 `float32`；动作使用 upstream 六动作索引，不自行重排。
- 训练奖励为 `sparse_reward + shaping_weight * sum(shaped_r_by_agent)`。保留两种原始奖励；PPO 默认将 shaping 权重从 1 线性降到 0，可用参数调整。
- 400 步是有限时域任务终点：`terminated=True, truncated=False`。这是当前实验定义，修改时必须同步 PPO、DQN 和评估。
- `reset(seed=...)` 重置队友历史和随机流。Greedy 使用的 NumPy 全局随机数暂时隔离到环境自己的随机状态；当前只支持单线程同步调用，不共享到并发线程。
- 支持 `greedy`、`stay`、`random`；保留 `teammate_factory` 扩展 Greedy 类队友的能力。

## 必须补充的 Robustness 测试

> 2026-12-09：最终报告的鲁棒性比较按 [最终评估方案](experiments/2026-12-09_final_robustness_protocol.md) 执行。该方案把预留的 test seeds 扩展为 `20000–20499`，并加入慢 Greedy 作为两种算法共同的未见队友；本节以下内容为最初约定，冲突时以该方案为准。

先分别训练 **PPO + Greedy** 和 **DQN + Greedy**，再冻结每个 checkpoint，仅替换评估队友，禁止测试时继续训练。

| 冻结学习者 | Greedy | Stay | Random |
| --- | --- | --- | --- |
| PPO | 同分布参考 | PPO + Stay | PPO + Random |
| DQN | 同分布参考 | DQN + Stay | DQN + Random |

- Stay 每步选择不移动；Random 每步独立、均匀选择全部六种动作，包括 Stay 和 Interact。以后若只随机移动，必须另起策略名称。
- 两种算法使用相同布局、400 步长度、玩家位置和预定义评估种子列表。各队友条件复用同一冻结模型，记录 checkpoint 和训练种子。
- 以无 shaping 的 delivery reward 和交付数为主要指标，报告相对 Greedy 的绝对下降；参考分数非零时再报告相对下降。
- 正式比较建议至少 3 个独立训练种子、每个模型每种队友至少 20 局；先按训练种子汇总，再做跨种子比较，不能把同一模型的多局当作独立训练重复。
- 保留逐局数据、均值和离散程度。训练配置调参用 validation seeds；最终 test seeds 独立固定，不根据测试结果挑模型。
- 初始约定：训练 seeds 为 `0, 1, 2`；validation seeds 为 `10000–10019`；最终 test seeds 预留 `20000–20049`。评估入口默认从 10000 开始，因此默认输出属于 validation，不作为最终测试结论。
- 后续可加不同 Greedy 随机性、概率性 Stay/Random、局中切换队友等压力场景，并提前固定策略定义。
- “DQN 与 Stay 重新训练”属于另一训练条件，不能替代“DQN 与 Greedy 训练后换 Stay”的 robustness 测试。
- Greedy 自身可以完成交付；仅 PPO/DQN + Greedy 分数高不足以证明学习者贡献。后续补充未训练学习者及 Greedy + Stay 等对照，并结合轨迹分析。

## 命令与实验产物

从仓库根目录运行：

```powershell
uv sync --locked
uv run python tests/setup_check.py
uv run python -m unittest discover -s tests -p 'test_*.py'
uv run python -m src.train_ppo --total-timesteps 100000 --seed 0 --output runs/ppo_seed0
uv run python -m src.evaluate --algorithm ppo --model runs/ppo_seed0/final_model.zip --episodes 20 --output runs/ppo_seed0/robustness.csv
```

短程验证可将训练参数改为 `--total-timesteps 128 --n-steps 64 --batch-size 32`，并使用独立输出目录。这只能验证管线，不能证明已学会合作。

训练保存配置、依赖版本、Monitor 日志、定期 checkpoint 和最终模型；SB3 会收集完整 rollout，实际步数可能略多于请求值，以 `training_summary.json` 为准。Monitor 中的回报包含训练 shaping，不能作为论文中的最终分数。
评估读取模型旁的 `config.json`，也可用 `--config` 显式指定；保存逐局 sparse reward、原始 shaped reward、队友与种子。现有输出路径禁止覆盖。

## 实现状态与待办

- 已实现：wrapper、三种队友、PPO 入口、shaping 衰减、checkpoint、可加载 PPO/DQN 的统一评估入口及 wrapper 自动检查。
- 尚未实现 DQN 训练；评估入口的 DQN 分支需在有真实 DQN 模型后验证。
- 已实现 PPO + Stay replay：`uv run python -m src.visualize_ppo_stay` 打开窗口；空格暂停、左右键逐步、R 重播、Esc 退出。也可加 `--html runs/ppo_seed0/ppo_stay_replay.html` 导出带进度条的离线 HTML。采用 upstream `StateVisualizer` 与原始素材，蓝色为 PPO（玩家 0），绿色为 Stay（玩家 1）；载入 Greedy 训练的模型，仅在评估时替换队友。
- 交付数、首次交付时间、队友阻塞比例、决策延迟、学习曲线和置信区间仍待实现；当前 CSV 只记录奖励和步数等基础数据。
- 已完成 seed 0 的首轮 100,000 步预算训练，实际收集 100,352 步；1–3 million steps 训练、多种子比较和奖励消融尚未完成。
- 原 proposal 提及 human gameplay split，但当前没有人类数据；如不引入该数据，后续报告应以在线训练与独立 validation/test scenarios 为准。

## 验证记录（2026-11-23）

- `tests/setup_check.py` 通过；wrapper 的 4 项 unittest 通过，覆盖 SB3 接口、终止/reset、奖励组合、队友复现、全局 RNG 隔离及 Monitor 下 shaping 回调。
- 完成 128 步短跑，验证最终模型和 checkpoint 保存、模型重新加载，以及三种队友各 2 局评估；仅作管线验证。
- PPO + Stay 可视化导出通过：离线 HTML 含 401 帧（t=0 至 t=400），已检查实际渲染图片；seed 10000、sparse reward 0，与评估记录一致。实时窗口模式另提供暂停和逐步控制。
- 可用 `uv run python -m src.export_replay_mp4` 将上述 HTML 原样转为 `runs/ppo_seed0/ppo_stay.mp4`，无需重新推理。已导出并逐帧解码验证：401 帧、10 fps、640×544、40.1 秒。
- 初始 PPO：训练 seed 0、`cramped_room`、400 步、Greedy 队友、100,352 个实际交互步，产物位于 `runs/ppo_seed0/`。完整训练命令见上文；使用的仓库基线为 `83b560b` 加本次尚未提交的实现，不能只靠该 commit 重现。
- 冻结最终模型，确定性动作，validation seeds `10000–10019`，每种队友 20 局；`runs/ppo_seed0/robustness.csv` 共 60 条逐局记录：

| 配对 | 平均 sparse reward | 局间标准差 | 相对 Greedy 的绝对下降 |
| --- | --- | --- | --- |
| PPO + Greedy | 200 | 0 | 0 |
| PPO + Stay | 0 | 0 | 200 |
| PPO + Random | 0 | 0 | 200 |

这是单个训练 seed 的初步 validation 结果，说明该模型在这些场景中依赖 Greedy 队友；不能据此推断其他训练种子、布局或算法的表现。局间标准差为 0 也不代表跨训练种子没有不确定性。下一步先检查轨迹与学习者实际贡献，再考虑扩大预算或调整训练策略。

## 后续开发维护规则

每次训练新模型后，必须在 `visualization/` 新增与该模型对应、名称明确的 `.py` 可视化入口，指向该次训练的权重和配置，并验证模型加载与 Overcooked-AI 原生渲染后，才算完成训练任务。保留已有模型入口，不覆盖。该目录只放各模型的可视化 Python 文件，视频、图片和其他产物存放在目录外。

当前 PPO v1 已封存至 `frozen/v1-11-23/`，包含最终权重、原始训练配置、实际步数与 SHA-256 manifest，副本与源文件哈希一致。后续版本使用新目录，不覆盖该快照；`frozen/` 已加入 Git 忽略规则。该权重与 Greedy 训练，Stay 仅为评估条件。

开始新任务时先读本文件与根目录 `AGENTS.md`。保持 PPO/DQN 的输入、奖励和评估预算可比；依赖变化同步 `pyproject.toml` 与 `uv.lock`。实验产物写入已忽略的 `runs/`，文档中记录使用的代码 commit、完整命令及验证结果。
