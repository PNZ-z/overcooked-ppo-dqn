# overcooked-ppo-dqn
Comparing PPO and DQN robustness to teammate behavior changes in Overcooked-AI

Implementation decisions, experiment requirements, and current progress are
maintained in [the project guideline](docs/PROJECT_GUIDELINE.md), including
frozen-policy evaluation with Greedy, Stay, and Random teammates.

## IMPORTANT(for TAs): project.zip and individual contributions
Please download the project.zip as the final project delivery. It could be found from the root directory of this repository.
The individual contribution documents could be found from the /individual_contribution subdirectory.

## DQN training and experiments

See the [DQN progress summary](src/DQN/PROGRESS.md) for the experiments and
results so far, and the [DQN experiment index](docs/experiments/dqn/README.md)
for replay, evaluation, and the per-episode results. The training entry point
is `uv run python -m src.DQN.train --help`.

## PPO training and evaluation

Run from the repository root after setup:

```powershell
uv run python -m unittest discover -s tests -p 'test_*.py'
uv run python -m src.train_ppo --total-timesteps 100000 --seed 0 --output runs/ppo_seed0
uv run python -m src.evaluate --model runs/ppo_seed0/final_model.zip --episodes 20 --output runs/ppo_seed0/robustness.csv
```

Training uses a Greedy teammate with linearly decaying team reward shaping.
Evaluation freezes the model and reports sparse rewards against all three
teammates. Use a fresh output path for each experiment.

## PPO v2 entropy experiment

PPO v2 code lives in `src/ppov2/`. It preserves v1's team shaping, MLP,
Greedy training teammate, and 100,000-step budget. Its entropy coefficient
decreases linearly from 0.2 to 0.1 over 300,000 steps. Training writes separate
episode contribution and rollout action/entropy diagnostics.

```powershell
uv run python -B -m src.ppov2.train
uv run python -B -m src.ppov2.evaluate
uv run python -B -m src.ppov2.archive
uv run python -B visualization/ppo_v2_greedy.py
uv run python -B visualization/ppo_v2.py
```

Run these commands from the repository root. Outputs use `runs/ppo_v2_seed0/`
and archives use `frozen/v2-11-27/`; existing outputs are never overwritten.
Archive after evaluation. The visualization entries load the archived model;
their optional `--mp4 runs/ppo_v2_seed0/replay.mp4` exports native graphics.

The single-seed validation checks both a higher mean sparse reward than
Greedy+Greedy and learner potting, soup pickup, or delivery in at least 16 of
20 Greedy-teammate episodes. Completing the training budget alone does not
mean these checks passed. Final test seeds remain reserved.

The first v2 run completed 100,352 steps and failed both checks: 179 mean sparse
reward against Greedy (baseline 180), with 0/20 active contribution episodes.
See [the v2 experiment report](docs/experiments/2026-11-27_ppo_v2_entropy.md).

### PPO v2.5 layout experiment

This experiment trains from scratch on `asymmetric_advantages` with the v2
training settings. It evaluates the model with Greedy, Stay, and Random, and
measures Greedy+Greedy on the same layout and validation seeds.

```powershell
uv run python -B -m src.ppov2.layout_ablation train
uv run python -B -m src.ppov2.layout_ablation evaluate
uv run python -B -m src.ppov2.layout_ablation archive
uv run python -B visualization/ppo_v2_5.py
```

The run is stored in `runs/ppo_v2_5_seed0/` and the archived model in
`frozen/v2.5-11-27/`. The viewer defaults to Greedy and accepts `--teammate stay`
or `--teammate random`.

## PPO v3 self-play and Greedy fine-tuning

Run these stages in order from the repository root. The pretraining checkpoint
is evaluated with Greedy before fine-tuning starts. Both phase checkpoints are
evaluated with Greedy, Stay, and Random on the same validation seeds.

```powershell
uv run python -B -m src.ppov3 selfplay
uv run python -B -m src.ppov3 evaluate-selfplay
uv run python -B -m src.ppov3 finetune
uv run python -B -m src.ppov3 evaluate-final
uv run python -B -m src.ppov3 archive
uv run python -B visualization/ppo_v3_selfplay.py --teammate greedy
uv run python -B visualization/ppo_v3_greedy.py
```

The runs are in `runs/ppo_v3_seed0/`, and the two frozen checkpoints are in
`frozen/v3-11-28/`. The self-play viewer uses the shared PPO policy for both
players when run without `--teammate`.

See [the PPO v3 experiment report](docs/experiments/2026-11-28_ppo_v3_selfplay.md)
for the phase-by-phase contribution and teammate-swap results.

## PPO + Stay visualization

```powershell
uv run python -m src.visualize_ppo_stay
```

Uses Overcooked-AI's `StateVisualizer` and game sprites. Blue is PPO (player 0);
green is Stay (player 1). Space pauses, arrow keys step, R replays, and Esc exits.
The episode is computed before the window opens. To export a standalone HTML
replay with playback controls and a timeline instead:

```powershell
uv run python -m src.visualize_ppo_stay --html runs/ppo_seed0/ppo_stay_replay.html
```

Open that HTML file in a browser. It works offline. The default checkpoint was
trained with Greedy; Stay is substituted only for evaluation. Use `--model`,
`--config`, `--seed`, or `--fps` to select another PPO run or playback speed.

## quick start
```
uv sync
uv run python tests/setup_check.py
uv run python src/baseline/run_greedy.py 
```

setup_check 会检查需要的环境
run_greedy 是基线，既两个greedy model的agent pair
