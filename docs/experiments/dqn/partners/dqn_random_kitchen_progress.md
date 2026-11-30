# DQN 与全程 Random 队友

主指标是冻结模型搭配 Random 的团队交付均分，每一份正确的汤计 20 分。每种验证队友均使用种子 10000–10019，每局 400 步，确定性选动作。最终测试集 20000–20049 预留。各训练种子的模型分别初始化；地图 cramped_room，训练预算 100000 步，单线程 CPU。代码基于 `d815c31` 加本地 DQN 实现。

| 组 | 训练队友 | 训练回报 |
| --- | --- | --- |
| A | 慢速 Greedy | 共享交付分＋线性衰减的个人事件奖励，复用已有权重 |
| B | Random | 同 A |
| C | Random | 共享交付分＋0.99 × 下一状态进度 − 当前状态进度 |

C 对厨房里每份汤分别计分后求和。未开火的纯洋葱锅按洋葱数计 1–3 分。装有三个洋葱时，烹煮中计 4 分，煮熟仍在锅里计 5 分，装盘后在玩家手中或台面上计 7 分。错误配方的成品、提前开火的少料锅和空锅计 0，终局下一状态进度取 0。C 不使用原有事件奖励及其衰减。辅助奖励可为负，训练日志中的 progress_total 是整局各步辅助奖励的未折扣总和。评估只使用原始团队交付分。

## 复现

正式训练前通过真实厨房状态转移测试和 400 步 Random 短训练。短训练产生 84 次梯度更新，保存并重新加载权重后完成 400 步确定性评估，原生回放位于 `runs/dqn/partners/dqn_random_progress_smoke/random_seed10000.mp4`。

下面命令从仓库根目录用项目虚拟环境运行。一次指定一个训练种子及组别，输出到新目录。三个训练种子为 0、1、2。正式比较使用 final_model.zip。

```powershell
$env:OMP_NUM_THREADS = '1'
$seed = 0
$name = "dqn_random_event_seed$seed"
python -m src.DQN.train --teammate random --shaping-source learner --seed $seed --total-timesteps 100000 --output "runs/dqn/partners/$name"
# C 组训练命令
$name = "dqn_random_progress_seed$seed"
python -m src.DQN.train --teammate random --reward-mode kitchen-progress --seed $seed --total-timesteps 100000 --output "runs/dqn/partners/$name"
# 对每个模型分别设置 $name；A 使用 dqn_greedy_wait50_seed0 等已有目录
python -m src.evaluate --algorithm dqn --model "runs/dqn/partners/$name/final_model.zip" --teammates random greedy stay --contributions --episodes 20 --seed 10000 --output "runs/dqn/partners/$name/random_series_validation.csv"
python -m "visualization.dqn.partners.$name" --teammate random --seed 10000 --mp4 "runs/dqn/partners/$name/random_series_seed10000.mp4"
```

## Seed 0 初筛

先训练并记录 B，再运行 C。三个冻结模型在 Random 条件下均为 0/20 局得分。学习者实际下锅次数分别为 A 组 0 次、B 组 21 次、C 组 0 次，正确开火次数均为 0。Greedy 条件下三组团队均分分别为 35、30、140，C 组 20 局中的全部 140 份得分汤均由 Greedy 交付。

## 配对复核

以下每格按 A / B / C 顺序列出团队均分。每种验证队友、每个模型各 20 局。

| 训练 seed | Random | Greedy | Stay |
| --- | --- | --- | --- |
| 0 | 0 / 0 / 0 | 35 / 30 / 140 | 0 / 0 / 0 |
| 1 | 0 / 0 / 0 | 21 / 0 / 17 | 0 / 0 / 0 |
| 2 | 0 / 0 / 0 | 160 / 0 / 2 | 0 / 0 / 0 |
| 三个种子均值 | 0 / 0 / 0 | 72 / 10 / 53 | 0 / 0 / 0 |

主指标的配对差值 B−A、C−B 在每个种子均为 0，平均差值均为 0。每组 60 个 Random 验证局，双方得分交付数均为 0，得分局数均为 0/60。Greedy 验证的平均差值为 B−A = −62、C−B = +43。C 在三个种子分别获得的 140、17、2 份得分汤均由 Greedy 交付。Stay 条件下两次改动的平均差值均为 0。

### Random 验证中的行为

每格为 20 局合计，按 A / B / C 顺序。开火只统计学习者启动正确三洋葱配方。

| 训练 seed | DQN 拿洋葱 | DQN 下锅 | DQN 正确开火 | DQN 取汤 |
| --- | --- | --- | --- | --- |
| 0 | 0 / 24 / 3 | 0 / 21 / 0 | 0 / 0 / 0 | 12 / 1 / 0 |
| 1 | 0 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 |
| 2 | 28 / 100 / 13 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 |

B seed 2 出现了 100 次拿洋葱却零次下锅；C 的三个种子均未下锅。在训练期，六个新模型各有 250 局，B 组团队分别交付 1、0、0 份正确的汤，C 组分别为 2、0、0 份。这三份得分汤都由 Random 队友交付。完整交付在采样中极少出现，无法仅凭这些实验确定其原因。

### 核验

6 次正式新训练各完成 100000 步、24984 次梯度更新，在线网络权重均发生变化。9 个模型共评估 540 局。A 的三个模型复评时共有字段与原始验证逐局一致。逐局核对双方交付分之和等于团队分、C 的训练回报等于团队分加进度奖励。9 个固定种子正式回放均验证为 401 帧、10 fps，18 项项目测试通过。
