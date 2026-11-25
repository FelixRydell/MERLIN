
############################################################################################################################
## In-game policy inference
############################################################################################################################

"""The Transformer uses the baseline's in-game rollout and sampling callbacks."""

############################################################################################################################
## Imports
#

from source.project.methods.ppo_baseline.policies.action import sample_action
from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks

############################################################################################################################
## Shared rollout and sampling callbacks
#

__all__ = ["make_ppo_rollout_callbacks", "sample_action"]

############################################################################################################################
