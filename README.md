# overcooked-ppo-dqn
Comparing PPO and DQN robustness to teammate behavior changes in Overcooked-AI

Implementation decisions, experiment requirements, and current progress are
maintained in [the project guideline](docs/PROJECT_GUIDELINE.md), including
frozen-policy evaluation with Greedy, Stay, and Random teammates.

## PPO training and evaluation

Run from the repository root after setup:

```powershell
uv run python -m unittest discover -s tests -p 'test_*.py'
uv run python -m src.train_ppo --total-timesteps 100000 --seed 0 --output runs/ppo_seed0
uv run python -m src.evaluate --model runs/ppo_seed0/final_model.zip --episodes 20 --output runs/ppo_seed0/robustness.csv
```

Training uses a Greedy teammate with linearly decaying team reward shaping.
Evaluation freezes the model and reports sparse rewards against all three
teammates. Use a fresh output path for each experiment. DQN training is pending.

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
