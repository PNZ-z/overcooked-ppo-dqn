# PPO v3 两阶段协议的 DQN 对照（seed 0）

参照 [组员 PPO v3 的固定提交](https://github.com/PNZ-z/overcooked-ppo-dqn/blob/13892f7/src/ppov3/train.py)，在本地 DQN 工作区（基线 d815c31）复用同一物理厨房、玩家特征及剩余时间、动作、共享团队交付分和两人的事件奖励之和。两阶段分别用 100352 个厨房步，对齐 PPO 报告的实际步数。每局 400 步、cramped_room、CPU 单线程，训练种子 0。

第一阶段两名玩家使用同一在线网络，分别从自身视角独立探索。每步存储两条经历。冻结最终权重后，分别搭配自身、Greedy、Stay、Random 评估。第二阶段载入第一阶段在线网络、目标网络和 Adam 优化器状态，使用固定正常 Greedy；只有蓝色的经历进入新的经验池。两个阶段共享累计 200000 个厨房步的线性奖励衰减，阶段交界处的权重为 0.49824。

对齐的超参数包括两层 64 单元 Tanh、学习率 0.0003、batch size 64 和折扣率 0.99。PPO 使用熵系数从 0.2 向 0.1 衰减、GAE 和裁剪更新。DQN 使用一步 TD、目标网络与容量 1000 的经验池，每 4 厨房步更新一次；每阶段前 64 步随机采样填充。第一阶段 epsilon 在前 10% 预算由 1 降至 0.05，第二阶段填充后使用 0.05。自博弈时经验池覆盖最近 500 个厨房步，Greedy 阶段覆盖 1000 个。切换时新建经验池，DQN 的目标同步计数按阶段重新开始。

主评估从空厨房出发、确定性选动作、无辅助分，种子 10000–10019，每种搭档 20 局。补充测试使用 epsilon=0.05 的冻结双 DQN，两个角色的随机流独立。这与 PPO 按策略概率采样是两种不同的随机选动作方法。PPO 结果取自组员记录，双 Greedy 参照为同批种子的 180 分。

## 复现

两阶段均完成 100352 个厨房步和 25072 次梯度更新，阶段末辅助奖励权重分别为 0.49824 和 0。已核对父模型哈希。DQN 自博弈阶段冻结后配自身、Greedy、Stay、Random，每种 20 局均为 0 分。补充双 DQN 的 epsilon=0.05 也为 0/20 局得分。Greedy 微调后搭配 Greedy、Stay、Random 三组均为 0 分。全部确定性评估中蓝色有效贡献局数均为 0。自博弈训练的前 250 个完整回合曾出现一次绿色正确交汤。两份回放各 401 帧、10 fps。共 140 局主验证、20 局补充验证；单训练种子。

组员报告 PPO 自博弈后 Greedy / Stay / Random 均分为 20 / 0 / 23，微调后为 191 / 0 / 1。自博弈后确定性双 PPO 为 0，采样双 PPO 为 22。对比仅限上述训练设置及验证条件。

### 命令

```powershell
$env:OMP_NUM_THREADS = '1'
$run = 'runs/dqn/selfplay/dqn_v3_protocol_seed0'
python -m src.DQN.experiments.ppo_v3_protocol selfplay
python -m src.evaluate --algorithm dqn --model "$run/selfplay/final_model.zip" --teammates selfplay greedy stay random --contributions --output "$run/selfplay/validation.csv"
python -m src.evaluate --algorithm dqn --model "$run/selfplay/final_model.zip" --teammates selfplay --epsilon 0.05 --contributions --output "$run/selfplay/epsilon005.csv"
python -m src.DQN.experiments.ppo_v3_protocol greedy
python -m src.evaluate --algorithm dqn --model "$run/greedy/final_model.zip" --teammates greedy stay random --contributions --output "$run/greedy/validation.csv"
python -m visualization.dqn.selfplay.dqn_v3_selfplay --mp4 "$run/selfplay/replay.mp4"
python -m visualization.dqn.selfplay.dqn_v3_greedy --mp4 "$run/greedy/replay.mp4"
```
