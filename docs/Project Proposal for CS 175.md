Project Proposal for CS 175

**Project Title: Agent in Overcooked**

**List of Team Members:**  
Peining Zhang, peiniz1, peiniz1@uci.edu  
Mingyang Yu, myu12, myu12@uci.edu  
Yinuo Peng, yinuop2, yinuop2@uci.edu

# 1\. Project Summary

This project will use DQN and PPO to train an agent through interaction with the [Overcooked-AI environment](https://github.com/HumanCompatibleAI/overcooked_ai), paired with a fixed rule-based teammate, to compare their cooperative performance.

# 2\. Problem Definition

Overcooked is a cooperative game where players have to work together to make dishes and serve. The cooperation may vary greatly depending the map, recipe, and the time it takes to complete. This project will try to train agents that work together to achieve high scores and perform well based on [HumanCompatibleAI/overcooked\_ai](https://github.com/HumanCompatibleAI/overcooked_ai). Inputs consist of room layout, recipes, agents’ positions, orientations, held items, counter objects, pot contents, cooking progress, and remaining time. The output will be one action for the learning agent. The environment executes both actions simultaneously.

# 3\. Proposed Technical Approach

We will train DQN and PPO agents separately in Overcooked-AI, each paired with a fixed [GreedyHumanModel](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/src/overcooked_ai_py/agents/agent.py) on a compatible three-onion-soup layout. A single-agent Gymnasium wrapper will combine both players’ actions and process observations and episode-end signals. Each model will use structured state features, a small MLP, and the [six original actions](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/src/overcooked_ai_py/mdp/actions.py): up, down, left, right, stay, and interact.

DQN will learn action values through experience replay, a target network, and epsilon-greedy exploration; PPO will learn a policy and state values from fresh trajectories. Both will learn cooperation from delivery rewards and auxiliary shaped rewards for intermediate cooking actions, with the shaping weight gradually decreasing during training. Performance will be evaluated using unshaped delivery rewards. We will establish baselines, train PPO, add DQN, and conduct reward ablations, starting with 100,000 steps before scaling to 1–3 million steps per run.

# 4\. Data Sets

This project does not require a pre-collected dataset, as DQN and PPO will learn directly through interactions with the Overcooked-AI environment. Training data will be generated during these interactions, including observations, actions, rewards, and state transitions.

# 5\. Experiments and Evaluation

**Primary metrics:** deliveries and delivery reward within 400 steps. Secondary metrics: time to first delivery, proportion of movement attempts blocked by the partner, and decision latency.	

We will use separate training, validation, and test runs rather than cross-validation. Human gameplay data will be split by complete episodes, while DQN and PPO will be evaluated on the same predefined scenarios across multiple random seeds.

# 6\. Software

* **Public environment and tools:** [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai) game logic, layouts, rule-based agents, and rendering; Gymnasium, PyTorch, NumPy, and Matplotlib.  
* **Public algorithms:** [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) and [standard DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html). Reuse algorithm implementations and develop our own experimental pipeline.  
* **Code we will write:** the single-agent wrapper, observation and reward processing, partner configuration, data splits, training and evaluation scripts, blocking metrics, and replay visualization.  
* **Versions and collaboration:** use GitHub and pin the repository commit and dependencies. The current [project configuration](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/pyproject.toml) uses Python 3.10. Adapt the environment to current Gymnasium/SB3 interfaces; the old PPO/BC training code is deprecated.

# 7\.  Individual Student Responsibilities

* **Mingyang Yu:** Develop the environment wrapper, integrate the fixed rule-based partner, implement state encoding and reward processing, and prepare shared data splits and evaluation configurations.  
* **Yinuo Peng:** Implement the DQN training pipeline, tune hyperparameters, conduct DQN reward ablations, and develop learning-curve and replay tools.  
* **Peinig Zhang:** Implement the PPO training pipeline, tune hyperparameters, conduct PPO reward ablations, and develop paired evaluation and statistical comparison scripts.  
* **All members:** Integrate components, analyze cooperation and failure cases, and contribute to the final report and presentation.

