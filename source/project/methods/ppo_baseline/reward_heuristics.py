
############################################################################################################################
## PPO reward heuristics
############################################################################################################################

############################################################################################################################
## Imports
##

from collections.abc import Mapping
import math
from typing import Any

import jax.numpy as jnp

############################################################################################################################
## Factory
##

def make_get_reward_heuristics(
    env: Any,
    config: Mapping[str, Any],
    *,
    blue_full_info: bool = False,
    red_full_info: bool = False,
):
    """Charge each optional unit decision once, scaled by its unit and team allowances."""
    team_cost = float(config["action costs"]["full team turn"])
    if not math.isfinite(team_cost) or team_cost < 0:
        raise ValueError("action costs/full team turn must be finite and nonnegative.")

    # Fixed per-unit allowances for this ruleset, independent of current readiness.
    # Aircraft can launch, recover and start resupply once each in the same turn.
    merlin_cap = env.sea["merlin square budget"] + env.Merlin_Mk2_dict["maximum ammunition load"] + 3
    wildcat_cap = env.sea["wildcat square budget"] + env.Wildcat_dict["maximum ammunition load"] + 3
    frigate_cap = 1 + env.Type_23_Frigate_dict["mtls"]["attacks per turn"]
    # Both submarines have two sensor actions. Kilo also has one snort.
    kilo_cap = 3 + env.Kilo_SSK_dict["torpedo"]["shots per turn"]
    akula_cap = (
        2 + env.Akula_SSN_dict["torpedo"]["shots per turn"]
        + env.Akula_SSN_dict["cruise missile"]["shots per turn"]
    )
    blue_share = team_cost / max(1, env.N_fr + env.N_me + env.N_wi)
    red_share = team_cost / max(1, env.N_ki + env.N_ak)

    ##

    def initialize_heuristic_state(game):
        """Keep existing checkpoint leaf shapes for older rollout states."""
        batch = game.turn.shape[0]
        n_red = env.N_ki + env.N_ak + env.N_no
        n_blue = env.N_fr + env.N_wa + env.N_mv + env.N_me + env.N_wi
        return {
            "RED precision": jnp.zeros((batch, n_red), dtype=jnp.float32),
            "BLUE precision": jnp.zeros((batch, n_blue), dtype=jnp.float32),
            "seen_nonsubs": jnp.zeros((batch, env.N_no), dtype=jnp.bool_),
        }

    ##

    def group_id(heads):
        group = heads[0] if isinstance(heads, (tuple, list)) else heads[:, 0]
        return jnp.asarray(group, dtype=jnp.int32).reshape(-1, 1)

    ##

    def get_reward_heuristics(new_gamestate, gamestate, actions, heuristic_state):
        group_B = group_id(actions["BLUE"])
        group_R = group_id(actions["RED"])
        turn = gamestate.turn
        valid = ~gamestate.done

        # Only unit groups incur costs. One decision can contain several sampled heads.
        cost_B = blue_share * (
            (group_B == 0) / frigate_cap
            + (group_B == 1) / merlin_cap
            + (group_B == 2) / wildcat_cap
        )
        cost_R = red_share * (
            (group_R == 0) / kilo_cap + (group_R == 1) / akula_cap
        )
        cost_B = jnp.where(valid & (turn == 0), cost_B, 0.0).astype(jnp.float32)
        cost_R = jnp.where(valid & (turn == 1), cost_R, 0.0).astype(jnp.float32)
        score_B = cost_R - cost_B
        rewards = {"BLUE": score_B, "RED": -score_B}
        metrics = {"BLUE/action cost": -cost_B, "RED/action cost": -cost_R}
        return rewards, heuristic_state, metrics

    ##

    return get_reward_heuristics, initialize_heuristic_state

##

def get_heuristic_weight(epoch, config):
    """Linearly reduce heuristic influence."""
    schedule = config["annealing"]
    start = schedule["start epoch"]
    end = schedule["end epoch"]

    if end <= start:
        raise ValueError("Annealing end epoch must exceed start epoch.")

    progress = min(max((epoch - start) / (end - start), 0.0), 1.0)

    return (
        schedule["initial weight"]
        + progress
        * (schedule["final weight"] - schedule["initial weight"])
    )

############################################################################################################################
