# PPO 与 DQN 项目阶段成果

截至 2026-11-29，项目已完成单智能体 wrapper、双 Greedy 基线和 PPO 的训练、封存、评估与原生回放流程。**3.5-random 是目前三种队友下表现最均衡的 PPO 权重**，团队均分为 119、180、114。DQN 目前有 checkpoint 评估入口，训练和同条件比较仍待完成。

三阶段训练、checkpoint 选择与独立出餐验收详见 [PPO 3.5-random 实验报告](2026-11-29_ppo_v3_5_random.md)。

## 训练预算与 checkpoint 选择

**100,000 是 proposal 为首轮实验设定的环境步预算。** 同预算有助于比较奖励、地图和队友设置。训练是否结束由各实验的步数上限和验证条件决定。proposal 预留了每次 100 万至 300 万步的扩展阶段。 [项目提案](../Project%20Proposal%20for%20CS%20175.md)

当前 PPO 每个 rollout 收集 1,024 个厨房步。请求 100,000 步时，SB3 跑完第 98 个 rollout，实际是 `98 × 1,024 = 100,352` 步。一个厨房步包含两名厨师各一次动作。自博弈每步给 PPO 两条经验，固定队友训练每步给 PPO 一条经验。

| 实验阶段 | 步数如何决定 | 实际训练步数 | 封存权重所在步数 |
| --- | --- | ---: | ---: |
| v1、v2、v2.5 | 每轮请求 100,000 步 | 各 100,352 | 各 100,352 |
| v3 自博弈、v3 Greedy 微调 | 每阶段请求 100,000 步 | 各 100,352 | 各 100,352 |
| Stay 反向课程 | 上限 200,704 步，空厨房开发评估通过后结束 | 65,536 | 65,536 |
| 3.5-rs 与无惩罚对照 | 每组请求 100,000 步 | 各 100,352 | 各 100,352 |
| 3.5-st | 固定 Greedy 短训，加密检查 checkpoint | 25,600 | 1,024 |
| 3.5-mix | 98 个 rollout，用 Greedy 和 Stay 开发结果选点 | 100,352 | 5,120 |
| 3.5-random | 同 mix | 100,352 | 92,160 |

表中均为当阶段的厨房步。3.5-random 从 v3 开始累计跑了 266,240 步，封存权重对应累计 258,048 步。mix 和 random 的训练入口用 `--steps` 调整预算，需传入 1,024 的整数倍。筛选时优先保留 Stay 标准开局至少 40 分、6 个开发开局至少 5 个出餐的权重，再比较 Greedy 开发均分。封存后的 20 个 Stay 留出开局单独评估。 [PPO 微调入口](../../src/ppov3/fine_tuning.py) · [反向课程入口](../../src/ppov3/stay_curriculum.py)

## 冻结权重的评估结果

以下是团队交付均分。训练使用 seed `0`，评估使用确定性动作、400 步回合及种子 `10000–10019`，每种队友 20 局，分数来自交付奖励。默认地图为 `cramped_room`，双 Greedy 基线 180 分。v2.5 使用 `asymmetric_advantages`，同图基线 240 分。

| PPO 版本 | 训练方式 | + Greedy | + Stay | + Random |
| --- | --- | ---: | ---: | ---: |
| v1 | 从头配 Greedy | 200 | 0 | 0 |
| v1 个人 shaping 对照 | 从头配 Greedy，只计 PPO 的事件 shaping | 200 | 0 | 0 |
| v2 | 增加熵系数调度 | 179 | 0 | 0 |
| v2.5 | v2 换布局 | 140 | 0 | 0 |
| v3 自博弈 | 两名厨师共享 PPO | 20 | 0 | 23 |
| v3 Greedy 微调 | 自博弈后固定 Greedy | 191 | 0 | 1 |
| Stay 反向课程 | 自博弈后从熟汤起步，过渡到空厨房 | 43 | 180 | 45 |
| 3.5 无惩罚对照 | 反向课程后固定 Greedy | 200 | 0 | 5 |
| 3.5-rs | 固定 Greedy，加出餐位堵路惩罚 | 206 | 0 | 0 |
| 3.5-st | 固定 Greedy，短训并筛选早期权重 | 19 | 180 | 41 |
| 3.5-mix | 70% Greedy + 30% Stay | 17 | 180 | 38 |
| **3.5-random** | **70% Random + 30% Stay** | **119** | **180** | **114** |

## 目前最明确的发现

- **高团队分需要结合 PPO 的实际行为看。** v1 配 Greedy 的 200 分全由 Greedy 交付，PPO 在评估中没有下锅、取汤或交付。v3 Greedy 微调后 PPO 平均下锅 8.75 次，团队得 191 分。 [个人 shaping 对照](2026-11-24_learner_shaping.md) · [v3 实验记录](2026-11-28_ppo_v3_selfplay.md)
- **反向课程跑通了独立出餐。** 自博弈权重配 Stay 得 0 分。反向课程后得 180 分，PPO 独立交付 9 份汤，20 个留出开局中有 18 个成功出餐。随后两组固定 Greedy 微调都掉到 0 分。堵路惩罚组平均堵 4.8 步，无惩罚对照平均堵 0 步，这轮没有观察到该惩罚额外减少堵路。 [Stay 反向课程评估](../../frozen/v3-11-28/stay_curriculum/evaluation.csv) · [3.5-rs 逐局评估](../../frozen/v3.5-rs-11-28/rs/evaluation.csv) · [无惩罚对照逐局评估](../../frozen/v3.5-rs-11-28/control/evaluation.csv)
- **3.5-random 保留独立做菜，同时改善了换队友表现。** 封存版在 Stay 留出开局 20/20 出餐。配 Greedy 时 PPO 贡献 119 分中的 90 分，配 Random 的 114 分全由 PPO 交付。Greedy 参与 checkpoint 筛选和评估，训练回合使用 Random 与 Stay。跑满 100,352 步后，random 为 `32 / 180 / 128`，同预算 mix 为 `187 / 0 / 25`，顺序为 Greedy、Stay、Random。 [3.5-random 封存评估](../../frozen/v3.5-random-11-29/evaluation.csv) · [random 满预算评估](../../runs/ppo_v3_5_random_seed0/full_budget_pairings/evaluation.csv) · [mix 满预算评估](../../runs/ppo_v3_5_mix_seed0/full_budget_pairings/evaluation.csv)

## PPO 与 DQN 对照的进度

目前 PPO 结果来自单个训练种子。20 局验证衡量同一份权重在不同评估条件下的表现。PPO 与 DQN 的正式对照还需要在相同 wrapper、地图、奖励和环境步预算下训练固定 Greedy 队友的两种算法，再冻结权重配 Greedy、Stay、Random。项目约定使用独立的训练种子和最终测试种子。3.5-random 可作为 PPO 的混合队友训练条件，单独报告。 [评估入口](../../src/evaluate.py) · [项目实验指南](../PROJECT_GUIDELINE.md)
