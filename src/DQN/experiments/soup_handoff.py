"""Evaluate a frozen ignition policy followed by a frozen soup delivery policy."""

import argparse
import json

from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from stable_baselines3 import DQN

from src.DQN.experiments.solo_curriculum import POT
from src.DQN.experiments.dish_recovery import ROOT as RECOVERY_ROOT
from src.DQN.experiments.soup_cooking import PARENT as DELIVERY_MODEL, UNLIT, CookingKitchen
from src.DQN.experiments.soup_ignite import FRESH_ROOT


IGNITION_MODEL = FRESH_ROOT / "final_model.zip"
OUTPUT = FRESH_ROOT.with_name("dqn_soup_handoff_seed0")
TWO_ONION_OUTPUT = OUTPUT.with_name(OUTPUT.name + "_two_onions")
PREPARATION_MODEL = RECOVERY_ROOT.with_name(
    RECOVERY_ROOT.name + "_drop_bonus_third_onion"
) / "mixed/step_10000.zip"


def roll_out(ignition, delivery, case=UNLIT, *, preparation=None, initial_onions=2, repeat=False):
    if repeat and preparation is None:
        raise ValueError("Repeated cooking requires a preparation policy")
    policies = {"preparation": preparation, "ignition": ignition, "delivery": delivery}
    controller = "preparation" if preparation is not None else "ignition"
    env = CookingKitchen((case,))
    try:
        obs, _ = env.reset(seed=10000)
        if preparation is not None:
            if initial_onions == 0:
                env.base_env.state.objects.pop(POT, None)
            else:
                env.base_env.state.objects[POT] = SoupState.get_soup(POT, num_onions=initial_onions)
            obs = env.encode_observation()
        green = env.base_env.state.players[1].pos_and_or
        trace = []
        first_delivery = None
        first_ready = None
        first_onion = None
        deliveries = []
        for step in range(1, env.horizon + 1):
            policy = policies[controller]
            action = int(policy.predict(obs, deterministic=True)[0])
            obs, reward, done, truncated, info = env.step(action)
            state = env.base_env.state
            assert state.players[1].pos_and_or == green
            blue = state.players[0]
            if first_onion is None and blue.has_object() and blue.get_object().name == "onion":
                first_onion = step
            score = float(info["sparse_r_by_agent"][0])
            if score > 0:
                deliveries.append(step)
                if first_delivery is None:
                    first_delivery = step
            soup = state.objects.get(POT)
            if first_ready is None and soup is not None and soup.is_ready:
                first_ready = step
            row = dict(step=step, controller=controller,
                       action=Action.INDEX_TO_ACTION[action], position=blue.position,
                       onions_in_pot=len(soup.ingredients) if soup is not None else 0,
                       reward=reward, delivery_score=score)
            if repeat:
                row.update(orientation=blue.orientation,
                           held=blue.get_object().name if blue.has_object() else None)
            trace.append(row)
            if controller == "preparation" and info["filled_pot"]:
                controller = "ignition"
            elif controller == "ignition" and info["learner_cooking_started"]:
                controller = "delivery"
            elif repeat and score > 0:
                controller = "preparation"
            if done or truncated:
                break
        summary = dict(seed=10000, steps=len(trace), fire=env.first_fire, ready=first_ready,
                       dish=env.first_dish, pickup=env.first_pickup, delivery=first_delivery,
                       blue_score=info["learner_sparse_reward"], green_score=info["teammate_sparse_reward"])
        if preparation is not None:
            summary.update(onion_pickup=first_onion, third_onion_potted=env.first_full_pot)
        if repeat:
            summary.update(deliveries=deliveries)
        return summary, trace
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-onions", action="store_true", help="Start with two onions and add a frozen preparation policy")
    two_onions = parser.parse_args().two_onions
    output = TWO_ONION_OUTPUT if two_onions else OUTPUT
    ignition_path = FRESH_ROOT.with_name("dqn_soup_ignite_west_seed0") / "final_model.zip" if two_onions else IGNITION_MODEL
    output.mkdir(parents=True, exist_ok=False)
    ignition = DQN.load(ignition_path, device="cpu")
    delivery = DQN.load(DELIVERY_MODEL, device="cpu")
    preparation = DQN.load(PREPARATION_MODEL, device="cpu") if two_onions else None
    summary, trace = roll_out(ignition, delivery, preparation=preparation)
    summary.update(ignition_model=str(ignition_path), delivery_model=str(DELIVERY_MODEL))
    if two_onions:
        summary["preparation_model"] = str(PREPARATION_MODEL)
    (output / "rollout.json").write_text(json.dumps(dict(summary=summary, trace=trace), indent=2))
    print(summary)


if __name__ == "__main__":
    main()
