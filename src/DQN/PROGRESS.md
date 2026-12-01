# DQN 实验进度

项目目标是在 Overcooked 中比较 DQN 和 PPO 的合作表现，并检查冻结策略更换队友后的表现。评价使用 400 步内的原始交付得分，同时记录双方的实际下锅、取汤和得分交付。一份正确交付的三洋葱汤计 20 分。 [项目提案](../../docs/Project%20Proposal%20for%20CS%20175.md)

## 最新冻结模型（2026-12-01）

单个原始动作 Double DQN 在三模型原有的 20 个空锅开局上，配 Greedy、Stay、Random 的均分为 **218、180、171**。配 Stay 每局独立送九份。配 Greedy 双方共同给 229 锅满锅投过料。另用项目预留的 50 个标准开局测试种子冻结评估，三种队友下均分为 **218、180、170.8**，换未参加训练的慢 Greedy 为 **173.2**。权重、完整回放、旧模型配对数据和一条复现命令见[本轮报告](../../docs/experiments/dqn/coordination.md)。

## 实验路线与结果

| 阶段 | 做了什么 | 主要结果 |
| --- | --- | --- |
| 基线与训练流程 | 跑通双 Greedy 基线、DQN 短训练和 100,000 步训练，以及模型重载、分玩家评估与回放。 | 双 Greedy 基线为每局 180 分。首个 DQN 配 Greedy 的团队均分为 14，得分全部由 Greedy 交付。 |
| 奖励与训练设置 | 比较团队辅助奖励与个人辅助奖励，试了更大的经验池、慢 Greedy、撞墙惩罚、延长探索、三步回报、固定奖励权重、开火奖励和仅奖励蓝色交付。 | 慢 Greedy 训练的 seed 0 模型在配正常 Greedy 的 20 局里亲自交付 19 份，训练 seeds 1、2 未复现个人得分交付。 |
| Random 与自博弈 | 从零配 Random，分别使用原个人辅助奖励和厨房进度奖励。试了共享 DQN 自博弈，以及参照 PPO v3 的自博弈后接 Greedy 微调。 | Random 奖励对照三个训练种子在搭配 Random 验证时均为 0 分。PPO v3 对齐实验中，DQN 在自博弈和 Greedy 微调后的冻结验证均为 0 分。 |
| 单模型独立做菜与遗忘 | 绿色固定 Stay。用从持汤到空厨房的课程加动作示范训练单模型，再试 Greedy 或 Random 微调、25% 单人经验复习及示范动作约束。 | 旧单模型在标准开局独立送出 9 份，得 180 分。普通微调时单人送达降到 0。25% 复习未保住技能，示范约束只在部分检查点和开局保住表现。 |
| 三模型接续 | 分练补料、开火和送餐。补满锅后保留后续回报，并混练从一颗与两颗洋葱开始补料。 | 补料模型第 3,000 步检查点接上其余两份权重后，两种补料开局都达到 20/20。移到空锅开局后，第一份也达到 20/20。绿色 Stay 时，20 个开局每局独立送出 6 份。 |
| 与移动队友合作 | 三个模型保持冻结，每一步按当前锅况和蓝色手中物品切换控制。用相同 20 个空锅开局和固定对应的验证种子测试 Greedy、Random 和两组对照。 | 已复核蓝色与 Greedy 给同一锅下料并由 Greedy 送达的案例。蓝色搭配两种移动队友都曾亲自送达。 |

## 上一轮三模型合作评估

| 蓝色 + 绿色 | 团队均分 | 得分局数 | 蓝色送达 | 绿色送达 |
| --- | ---: | ---: | ---: | ---: |
| 三模型 DQN + Greedy | 30 | 9/20 | 5 | 25 |
| 三模型 DQN + Random | 18 | 13/20 | 18 | 0 |
| 三模型 DQN + Stay | 120 | 20/20 | 120 | 0 |
| Stay + Greedy | 53 | 8/20 | 0 | 53 |

送达数为 20 局合计。Greedy 接力示例中，蓝色放第一和第三颗洋葱，绿色放第二颗并完成取汤和送达。第二锅由蓝色取汤，之后蓝色一直在锅前重复交互，未走向交餐口。对照组均分为 53，三模型加入后在这批开局上的均分低 23。当前移动队友结果是三模型组合在单训练种子下的验证。最终测试及可比设置下的 PPO / DQN 合作比较仍待完成。 [80 局逐局结果](../../docs/experiments/dqn/cooperation_step_3000.csv)

## 代码与记录

- [DQN 训练入口](train.py)、[奖励与统计](rewards.py)、[自博弈](selfplay.py)。
- [Stay 连续做汤](experiments/soup_handoff.py)、[Greedy / Random 合作评估](experiments/soup_cooperation.py)。
- [旧 180 分模型](../../docs/experiments/dqn/curriculum/dqn_solo_curriculum.md)、[微调和 25% 复习](../../docs/experiments/dqn/curriculum/dqn_solo_rehearsal.md)、[Random 奖励对照](../../docs/experiments/dqn/partners/dqn_random_kitchen_progress.md)、[两阶段自博弈对照](../../docs/experiments/dqn/selfplay/dqn_ppo_v3_protocol.md)、[三模型训练及验证](../../docs/experiments/dqn/curriculum/dqn_soup_pickup.md)。

[实验索引与复现命令](../../docs/experiments/dqn/README.md)汇总了运行入口。模型权重、完整逐步轨迹和回放在本机 `runs/dqn/` 下，由 Git 忽略。
