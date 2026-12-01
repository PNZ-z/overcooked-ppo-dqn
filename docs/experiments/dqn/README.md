# DQN 实验

[DQN 实验进度](../../../src/DQN/PROGRESS.md)按顺序汇总已尝试的方案、主要结果和待完成的比较。

训练入口是 [src/DQN/train.py](../../../src/DQN/train.py)，奖励和行为统计在 [src/DQN/rewards.py](../../../src/DQN/rewards.py)。[合作评估入口](../../../src/DQN/experiments/soup_cooperation.py)使用补料、开火和送餐三个冻结模型，并按厨房状态切换蓝色的控制策略。

## 单网络协作模型

本轮封存的原始动作 Double DQN 在历史 20 个开局上配 Greedy、Stay、Random 分别得到 **218、180、171**。标准开局的独立 50-seed 测试为 **218、180、170.8**。模型、示范对照、逐局比较、完整回放及复现入口见[训练与冻结评估](coordination.md)。

## 历史三模型验证结果

在 `cramped_room` 的 20 个空锅开局中，每局 400 步。绿色 Stay 时，蓝色每局独立送达 6 份。搭配 Greedy 时团队均分 30，蓝色送达 5 份、绿色送达 25 份，份数按 20 局合计。相同开局下，蓝色 Stay、绿色 Greedy 的团队均分为 53。搭配 Random 时团队均分 18，18 份得分汤均由蓝色送达。这些结果来自同一组冻结权重。

[逐局合作验证 CSV](cooperation_step_3000.csv)包含四组共 80 局，每行记录队友、开局、种子、双方的原始交付得分及有效操作。每份得分汤为 20 分。下锅和取汤次数独立统计。

## 关键实验记录

- [空锅出餐、连续做汤与合作验证](curriculum/dqn_soup_pickup.md)
- [旧 180 分单人模型及首次 Greedy 微调](curriculum/dqn_solo_curriculum.md)
- [25% 单人经验复习的配对对照](curriculum/dqn_solo_rehearsal.md)
- [Random 队友与厨房进度奖励对照](partners/dqn_random_kitchen_progress.md)
- [与组员 PPO v3 对齐的 DQN 自博弈实验](selfplay/dqn_ppo_v3_protocol.md)

## 复现

从仓库根目录运行以下命令。合作评估需要事先准备实验报告所列的三个模型权重，输出使用新文件名。

```powershell
uv run python -m unittest discover -s tests -p 'test_*.py'
uv run python -m src.DQN.train --help
uv run python -m src.DQN.experiments.soup_cooperation --output runs/dqn/cooperation_recheck.json
```

训练权重、完整逐步轨迹和回放存放在本地 `runs/`；该目录由 Git 忽略。
