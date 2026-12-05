# Training notes

Design notes on the training code, the population search and the Ataraxos variant.

## Discounting: gamma and lambda per round

`gamma` and `gae_lambda` (both in `methods/ppo_baseline/configs/ppo.yml`) are applied once per
**round**, never per decision. Inside a round the GAE trace is an undiscounted, un-decayed sum, so the
outcome of a round reaches every decision in it. Previously lambda decayed at every tick, including
the opponent's ticks, which cut the trace off after roughly 20 decisions. `ppo.yml` is now the only
place to set `gamma`; a different `gamma` in the run config raises an error. (Before, `ppo.yml`'s
gamma was silently ignored.)

## `reuse` replaces `ppo.yml` `epochs`

The run config's `"reuse"` is the number of PPO passes over each collected rollout. `ppo.yml` no
longer has `epochs`. Deployment updates still use `deployment_epochs`.

## `optimization step length`: chunked collection

`"rollout steps"` must be a multiple of `"optimization step length"`, and that length must be a
multiple of `ppo.yml` `sequence_length`.

1. The rollout is collected in chunks of `optimization step length` decisions. Each chunk moves to
   host (CPU) memory before the next starts, so the device only holds one chunk.
2. GAE runs over the full rollout. Only the small reward/value/done arrays go to the device.
   Advantages are normalised over the whole rollout.
3. Each PPO pass (see `reuse`) visits the time chunks in a fresh random order, sending one chunk at a
   time to the device. Minibatches are shuffled within a chunk.
4. Deployment data is compacted on the host to completed games before it reaches the device.

Chunking changes memory use and minibatch composition only. The game, rollout and targets are the
same.

## Population search (`training/population.py`)

The search is configured in `scripts/train_agents.py`, in the run config block
`"population based training"`:

- `apply`: `True` runs the search; `False` runs one normal training run.
- `members` and `generations`.
- `epochs per generation`: this replaces `epochs`.
- `search seed`.
- `parallel members`, `member memory gib` and `member gpu memory gib`: see below.
- `resume`.

Unknown keys raise an error. The block is not written into the `run.*` paper values; the `pbt.*`
keys already hold these settings. Each member trains with `apply: False`.

The old selection scored members against the epoch-0 agents and needed a `panel.json` that nothing
wrote, so it could not complete a generation. It now works as follows.

* Each trial writes its final agents to `agents.msgpack`.
* After each generation, `python -m source.project.training.population_eval <spec>` plays:
  * every member's BLUE against every other member's RED;
  * every member against anchors: the epoch-0 agents, the winners of the last `league size`
    generations, and a scripted **drive-north BLUE** (`methods/ppo_baseline/scripted.py`). The
    scripted BLUE only finishes turns and moves every ship north at top speed; it tests whether RED
    can intercept.
* Every match gets its own evaluation key, derived from the spec's `seed` and the match's position in
  the match list. Matches are independent samples, and reruns with the same seed are reproducible.
* Score = `min(mean BLUE win rate, mean RED win rate)`, so a setting cannot win by letting one side
  collapse.
* Settings live in `methods/ppo_baseline/configs/population.yml` (`evaluation games`, `league size`).
  Results are in `runs/pbt/yYY_wWW/NN_Weekday/NNN/`, the same layout as single PPO runs
  (`runs/ppo_baseline/...`): `generation_*/crossplay.json`, `population.jsonl`, `best.json` and
  `pbt_values.tex`. Runs before 2026-11-26 used `runs/pbt/population_*`.

### Resuming a crashed search

`"resume": "y26_w48/03_Thursday/000"` in the block continues a search in its own folder.
The path counts from `runs/pbt/`; an absolute path also works. Generations with all members in `population.jsonl` are not retrained. Their recorded scores
are ranked again with the same `search seed`, so the same members are replaced, with the same donors
and the same ×0.8/×1.25 steps, as in the original run. Training then continues with the first
unfinished generation, and that generation's partial folder is renamed `generation_NNN_failed`.
Use the same run config, method configs, `members`, `epochs per generation` and `search seed`.
A mismatch in a member's settings, epoch or parent checkpoint raises an error. Changing the base
learning rates or entropy coefficients also causes one. Runs from code before the per-team
learning rates (a single `learning_rate` key in `population.jsonl`) cannot be resumed.

## Calmer action updates (after the first population run)

The first population run (generation 1, 50 epochs per member) learned: BLUE went from 0% to about
28% self-play wins and games grew from about 4 to 18 rounds. But every action update moved the policy
far: KL 0.1–0.18 and clip fraction 0.5–0.65, both rising over training. The lowest learning rate
(3.2e-5) clearly did best. Changes:

* `ppo.yml` `minibatch_sequences`: 16 → 64. That is 4× fewer, 4× larger Adam steps per rollout. It
  also uses the GPU better, since the update was about 90% of epoch time.
* `ppo.yml` `target_kl: 0.03`. An action update stops its remaining minibatches once one minibatch's
  estimated KL to the rollout policy exceeds this. `null` disables it. Deployment updates are not
  KL-stopped. `update/action/*/kl_stopped` and `optimizer_steps` show how often it triggers.
* `opt_action.yml` `learning_rate`: 6e-5 → 3e-5, now per team (`{BLUE: 3e-5, RED: 3e-5}`; a single
  number still applies to both teams). It sets each team's action-policy optimizer, for both the
  PPO baseline and ataraxos; the deployment optimizers keep `opt_deploy.yml`.
* `ppo.yml` `entropy_coefficient` is now per team (now `{BLUE: 0.02, RED: 0.02}`; BLUE was 0.01 until
  its entropy kept falling in the second population run). A single number still
  applies to both teams. Each team's coefficient covers its action and deployment policies. RED's
  action entropy collapsed (3.8 → 2.2) while BLUE's did not.
* The population search tunes four settings: `learning_rate.BLUE`, `learning_rate.RED`,
  `entropy_coefficient.BLUE` and `entropy_coefficient.RED`.

## Parallel population members

`"parallel members": N` (default 1) in the block trains
up to N members of a generation at the same time. They share the GPU. Each parallel member starts with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, because by default JAX reserves 75% of the GPU per process.

The real number running at once is capped by RAM: `floor(MemAvailable / member memory gib)` (default 9),
checked at the start of each generation, and the run prints a line when it caps. One member peaks
at about 8 GiB of CPU RAM (batch size 64, rollout steps 256). With WSL's default memory limit
(half the PC's RAM) only one or two fit. Raise the limit in `%UserProfile%\.wslconfig`
(`[wsl2]` / `memory=28GB`), then run `wsl --shutdown`.

GPU memory is capped too. Without preallocation, JAX grows its GPU memory on demand and keeps it
until the process exits. The members that keep running then take over the memory a finished
member released, and a member that starts later in the generation fails with a CUDA error. This
happened on a 12 GB GPU in generation 3. Each parallel member is therefore capped at
`member gpu memory gib` (default 3.5) with `XLA_PYTHON_CLIENT_MEM_FRACTION`. The number running at
once is limited to `floor(0.9 × GPU memory / (member gpu memory gib + 0.5))`, with 0.5 GiB per process
for the CUDA context. On a 12 GB GPU that is 2 members. A member's arrays peak at about 2.1 GiB, but
fragmentation needs headroom: a 2.5 GiB cap ran out of memory in the update. JAX's `platform`
allocator avoids fragmentation, but it made the update 3–4× slower. `"member gpu memory gib": 0`
removes the cap.

The cap covers only JAX's array pool. A member also holds a CUDA context, cuBLAS/cuDNN and compiler
scratch outside it, so `nvidia-smi` shows about cap + 0.4–1.3 GiB per member. With
`"member gpu memory gib": 5` on a 24 GB GPU, 3 members run at a time (3 × ~6.3 GiB ≈ 19 GiB); 4 at a time
needs a cap of at most 4.

Members start one at a time, at least 20 s apart. The cap on parallel members, set at the start
of each generation, keeps every running member's share within the machine. On top of that, a member
starts only when `nvidia-smi` and `/proc/meminfo` show room for one member right now; this guards
against memory used by other programs. While a member waits, the main log says why, at most once a
minute. If a member fails (for example a CUDA out-of-memory error, or SIGKILL
from the Linux/WSL out-of-memory killer), the main log prints the failure and the end of its log at
once. That log is kept as `train_failed_N.log`. The member is restarted from its parent checkpoint
when there is room, up to 2 times. After that the other members are stopped and the generation
fails, so `"resume"` can continue the run.

In parallel mode, member output goes only to `generation_*/member_*/train.log`; the main log gets
a start and a finish line per member. The memory line in each `train.log` covers that member's
process only.

## Ataraxos method (`methods/ataraxos`)

This method is inspired by Ataraxos, the Stratego agent of Sokota et al., "Scalable Decision-Making
for Games of Imperfect Information" (arXiv 2511.07312, App. D). Only its
self-play training is implemented here. The belief network and test-time search are not.

To use it, set `"BLUE method": "ataraxos"` and `"RED method": "ataraxos"` in `scripts/train_agents.py`,
or pass `--blue ataraxos --red ataraxos`. Runs go to `runs/ataraxos/...`.

**Training (shared with PPO, `ppo_baseline/update.py`):** clipped PPO, plus two Ataraxos terms. Both
are configured in `ataraxos/configs/ppo.yml`, which is used when both teams are ataraxos.

- `data_kl_coefficient` (0.1) × KL(π ‖ π_data). The paper writes an exact KL. Here it is sampled
  from the recorded actions as r·log r − (r − 1), with r = π/π_data. Our policy chooses several
  heads in a row, so the exact KL would need the old network along every head.
- `magnet_coefficient` / epoch^`magnet_exponent` (0.05 / epoch^0.3) × KL(π ‖ uniform) on the action
  policy. The magnet picks each head's choice uniformly among the legal ones, as the paper's magnet
  picks a piece and then a move uniformly. Per head this is log(legal options) − entropy, so it acts
  as an annealed entropy bonus, and `entropy_coefficient` is 0.
- `magnet_deploy_coefficient` (0.1) does the same on the deployment policy. The paper instead adds
  an entropy temperature of 0.1 / iteration^0.3 to the setup advantage and learns a
  conditional-entropy output; that is not implemented.
- The epoch for annealing is the training epoch saved with the rollout state. It continues across
  checkpoints, resumed runs and population generations. The paper also decays the move learning
  rate (0.5 / iteration^1.1, clipped); that is not implemented.

All four keys exist in the PPO baseline's `ppo.yml` too, at 0 (off). The regularization can
therefore be tested without the Transformer architecture.

**Advantage filtering:** for ataraxos teams, each update trains only on the
`ataraxos action keep fraction` (0.25) of decisions with the largest |raw advantage|. It also skips
any decision with |advantage| < `ataraxos advantage threshold` (0.01). The paper uses the same two
rules and reports a 2.5× faster iteration.

**Weight averaging (any method):** run config `"weight averaging": {"decay": 0.9, "evaluate": True}`.

- After every epoch, average ← decay × average + (1 − decay) × weights, for both teams' action and
  deployment policies.
- The average is saved as `epoch_N/ema_agents.msgpack` next to each checkpoint, and restored on resume.
- The paper averages with 0.999 per gradient step over millions of steps. We take far fewer steps,
  so the average is per epoch; 0.9 covers about the last 10 epochs.
- With `evaluate: True`, the population search's cross-play uses the averaged weights.
- The learning curve and game statistics use the trained (current) weights: their `"weights"` is
  `"current"` (since 2026-12-01; `"average"` uses the saved average, `"auto"` follows `evaluate`).
- The best-response runs always use current weights, since the responder trains against them.
- The in-training tests (against initial and prior agents, and the best response) also use current
  weights.

**Networks:**

- Action policy: a Transformer over board patches, numeric features and the last `history_length`
  decisions (`policies/action.py`, `policies/encoder.py`).
- Deployment policy: a Transformer over one token per unit (`policies/deployment.py`). Each token
  holds the unit's identity, whether it is placed, its placement, and a marker for the unit placed
  next. It reuses the baseline's autoregressive placement heads and value head.
- The settings are in the `transformer` sections of `ataraxos/configs/params_action.yml` and
  `params_deploy.yml`. The deployment network runs in float32, so sampling and replay
  log-probabilities match.
- Sizes are matched to the PPO baseline:
  - Action networks: ataraxos 160 wide × 4 layers, 1.95M (BLUE) / 1.77M (RED) parameters; PPO
    baseline 1.95M / 1.80M.
  - Deployment networks: ataraxos 64 wide × 2 layers, 0.19M / 0.17M; PPO baseline MLP 0.15M / 0.11M.
  - The paper's networks are much larger: 12.6M (setup) and 14.7M (move).

**PPO baseline size (since 2026-11-27):** `cnn_layer_strides: [1, 2, 2]` in `params_action.yml`
shrinks the board from 24×24 to 6×6 before the flatten. Before, the single Dense layer from
24×24×64 to 256 held 9.4M of the 10.8M parameters. Older runs keep their saved configs and still
load; the key is optional, and without it every layer uses `cnn_strides`. A population search
started before this change cannot be resumed with the new config, because its checkpoints have the
old shapes. For that, set `cnn_layer_strides: null` while resuming.

**Tools:** the learning curve, best response and population search all work for ataraxos runs. They
build the agents from the run's own saved configs for its methods. For ataraxos, the population
search tunes `magnet_coefficient.BLUE/RED` instead of the entropy coefficients, alongside the
learning rates.

## Best response during training (`best response` in `train_agents.py`)

Every `test dictionary/best response/interval` epochs, normal training runs a short best-response test.
It trains a separate copy of BLUE's action policy against the current RED for `best response/epochs`
update cycles, and then does the same for RED. The updates use complete games and +1/-1 outcomes, and
the main training is not changed.

`evaluation cycles` (default: halfway and the last cycle; `train_agents.py` uses `[25, 50]` with
`epochs: 50`) sets after which cycles the response is validated on `evaluation games` games. The
unchanged policy (cycle 0) and the last cycle are always validated. The best of these candidates is
then measured on `test games` new games, and compared with the unchanged policy on the same games.
Before 2026-11-27 the cycles were fixed at 0, 1, 2, 5, 10 and 20.

Each cycle trains on `training games` complete games (default: the run's `batch size`). Since
2026-11-28 the response update streams each batch to the GPU in time slices of `optimization step
length` decisions, like main training, so its GPU memory no longer grows with game length. Before that
the update held every whole game on the GPU at once and could run out of memory on later checkpoints,
where games are longer. `verify probabilities: true` turns the old full-history log-probability check
back on; it needs whole games on the GPU again, so it disables the slicing.
