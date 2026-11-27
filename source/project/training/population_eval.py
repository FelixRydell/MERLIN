
############################################################################################################################
## Population cross-play evaluation
############################################################################################################################
#
# Run as:  python -m source.project.training.population_eval <spec.json>
#
# The spec names member snapshots (agents.msgpack written at the end of each
# trial) and anchor opponents. Every BLUE plays every RED it is paired with.
# Each match gets its own evaluation key (spec["seed"] folded with the match's
# index), so matches are independent but reproducible. Results go to spec["output"].

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from flax import serialization
from collections.abc import Callable

##

def _terminal_reward(env):
    def reward(new_game, old_game):
        blue_won, _ = env._terminal_status(new_game)
        ended = new_game.done & ~old_game.done
        return jnp.where(ended, jnp.where(blue_won, 1.0, -1.0), 0.0).astype(jnp.float32)
    return reward

##

def run(spec: dict[str, Any]) -> dict[str, Any]:
    from source.project.training.train import _setup_match
    from source.project.training.evaluation import make_evaluate_agents
    from source.project.methods.ppo_baseline.trainer import PPOTrainer
    from source.project.methods.ppo_baseline.evaluation import snapshot_agents
    from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks
    from source.project.methods.ppo_baseline.scripted import make_drive_north_blue

    jax.config.update("jax_default_matmul_precision", "highest")
    config = dict(spec["run_config"])
    trainer = PPOTrainer()
    # Same seed as fresh training, so these template parameters ARE the epoch-0 agents.
    trainer.setup(_setup_match(
        config, config.get("BLUE method", "ppo_baseline"), config.get("RED method", "ppo_baseline"),
    ))
    env = trainer.env
    initial = snapshot_agents(trainer)

    settings = {
        "games": spec["games"], "batch size": min(spec["games"], config["evaluation"]["batch size"]),
        "chunk steps": config["evaluation"]["chunk steps"],
        "max steps": spec.get("max steps", 4096),
    }
    callbacks = make_ppo_rollout_callbacks(
        env, trainer.get_obs_B, trainer.get_obs_R, top_p=config["evaluation"].get("top p", 1.0),
    )
        ##

    def build_evaluator(infer_sample_act_B: Callable[..., Any]):
        return make_evaluate_agents(
            env=env,
            infer_sample_act_B=infer_sample_act_B,
            infer_sample_act_R=callbacks["infer_sample_act_R"],
            infer_sample_dep_B=trainer.infer_sample_dep_B,
            infer_sample_dep_R=trainer.infer_sample_dep_R,
            get_dummy_hist_B=trainer.get_dummy_hist_B,
            get_dummy_hist_R=trainer.get_dummy_hist_R,
            get_reward=_terminal_reward(env),
            config=settings,
        )

    ##

    evaluate_neural = build_evaluator(callbacks["infer_sample_act_B"])
    evaluate_north = build_evaluator(make_drive_north_blue(env))

    ##

    def load(path):
        return serialization.from_bytes(initial, Path(path).read_bytes())

    def states(blue, red):
        templates = {"action": trainer.train_states_action, "deploy": trainer.train_states_deploy}
        return {kind: {
            team: templates[kind][team].replace(
                params=jax.device_put(source[kind][team]),
                opt_state=(), step=jnp.asarray(0, dtype=jnp.int32),
            )
            for team, source in (("BLUE", blue), ("RED", red))
        } for kind in ("action", "deploy")}

    ## Participants: (name, params, can play BLUE neural, can play RED, scripted BLUE?)
    members = {m["name"]: load(m["snapshot"]) for m in spec["members"]}
    anchors = {"initial": initial}
    anchors.update({a["name"]: load(a["snapshot"]) for a in spec.get("anchors", [])})    
    root_key = jax.random.fold_in(jax.random.PRNGKey(spec["seed"]), 0x504254)

    blues = [(name, params, False) for name, params in {**members, **anchors}.items()]
    blues.append(("drive_north", initial, True))   # scripted actions, initial BLUE deployment
    reds = list({**members, **anchors}.items())

    matches = []
    for blue_name, blue_params, scripted in blues:
        for red_name, red_params in reds:
            if blue_name == red_name:
                continue
            if blue_name not in members and red_name not in members:
                continue  # anchor-vs-anchor results are not needed for ranking
            key = jax.random.fold_in(root_key, len(matches))
            start = time.perf_counter()
            evaluate = evaluate_north if scripted else evaluate_neural
            result = evaluate(states(blue_params, red_params), key)["BLUE"]
            # Unfinished games make the evaluator report NaN; rank on finished games and report the count.
            finished = result["completed_games"]
            rate = result["wins"] / finished if finished else 0.5
            matches.append({
                "blue": blue_name, "red": red_name,
                "blue_win_rate": rate,
                "games": result["games"], "unfinished": result["unfinished_games"],
                "seconds": round(time.perf_counter() - start, 1),
            })
            print(f"  {blue_name:>14} (BLUE) vs {red_name:<14} (RED): "
                  f"BLUE win {rate:.1%}  unfinished={result['unfinished_games']}  "
                  f"[{matches[-1]['seconds']}s]", flush=True)
    return {"matches": matches, "members": list(members), "anchors": [*anchors, "drive_north"]}

##

def score_members(results: dict[str, Any]) -> dict[str, dict[str, float]]:
    """BLUE/RED = mean win rate over every opponent faced; score = min(BLUE, RED)."""
    scores = {}
    for name in results["members"]:
        as_blue = [m["blue_win_rate"] for m in results["matches"] if m["blue"] == name]
        as_red = [1.0 - m["blue_win_rate"] for m in results["matches"] if m["red"] == name]
        blue = sum(as_blue) / len(as_blue)
        red = sum(as_red) / len(as_red)
        scores[name] = {"BLUE": blue, "RED": red, "score": min(blue, red)}
    return scores

##

if __name__ == "__main__":
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text())
    results = run(spec)
    results["scores"] = score_members(results)
    Path(spec["output"]).write_text(json.dumps(results, indent=2, allow_nan=False))
