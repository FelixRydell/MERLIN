# Merlin environment debugger

This is a local, solo debug interface: one person controls BLUE and RED. Every accepted game action calls the existing `Merlin_Env`. The browser does not implement a second game engine. The existing manual/multiplayer server can remain separate.

## Place the files

Extract this archive in your project root. It adds:

```text
source/project/visualization/gui/
    server.py
    controller.py
    serialization.py
    prepare_environment.py
    static/
```

Keep your existing `source/project/environment/` files and `configs/`. The GUI loads the current YAML files from your project.

## Prepare the environment once

The completed environment requires `has_flown` and `stingrays_fired_this_turn` in both helicopter classes. The later rule clarification also means the initial deck-alert allowance must be 240 minutes, rather than zero.

From the project root, run:

```bash
python -m source.project.visualization.gui.prepare_environment --check
python -m source.project.visualization.gui.prepare_environment
```

The script adds only missing fields and corrects the two known initialisers. It preserves `.before_gui` backups and stops if it cannot recognise your code. It does not replace your environment with a different implementation. If you already made these changes, it leaves them unchanged.

Ensure the earlier circular import is fixed: `utils.py` must not import `Merlin_Env` at module level. Import it inside `load_act_config_from_yaml` instead.

## Run on Ubuntu

Activate your existing project Python environment, then run from the project root:

```bash
python -m uvicorn source.project.visualization.gui.server:app --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000>. The server uses your project's JAX and PyYAML, plus FastAPI and Uvicorn. No packages were installed while producing these files. Run one worker: debug sessions are process-local and disappear when the server restarts. Avoid auto-reload if you want to keep a session.

For a nonstandard config location:

```bash
MERLIN_CONFIG_DIR=/absolute/path/to/configs python -m uvicorn source.project.visualization.gui.server:app --host 127.0.0.1 --port 8000 --workers 1
```

For VS Code SSH, forward port 8000 to your local machine. Keep `MERLIN_SERVER = ''`. For a separately hosted frontend, set `MERLIN_SERVER` to the backend URL and set `MERLIN_ORIGINS` on the backend to the frontend's origin. This is a trusted local debugging tool; it is not a production multiplayer service.

## Play

1. Start with the suggested deployment. Select ships/submarines/NonSubs and click squares to reposition them. Choose helicopter hosts from the menus. Advanced deployment JSON contains the WSM boundaries and `[shallow, deep]` allocation rows. Coordinates are zero-based; boundary 12 separates columns 0–11 from 12–23.
2. Set a random seed, then click **Deploy and start round 1**. The environment validates deployment.
3. Select a current-team unit, an action, and its choice. Click **Execute action**. For helicopter movement or square attacks, clicking the board selects a choice; execution remains explicit.
4. Use **Finish turn** to set final courses/speeds and pass control. Ship/submarine moves happen here, not by dragging pieces.
5. Change between omniscient, BLUE, RED, and follow-active-team views. Raw state inspection is restricted to that selected perspective. This checks the environment's explicit knowledge fields; a future learned observation encoder is a separate component to validate.
6. **Undo action** restores the prior state and RNG. Repeating an identical action after undo produces the same random result. Rejected actions do not advance the RNG.

The UI offers action codes; it does not claim all offered actions are currently legal. Movement highlighting and target filtering are conveniences. `checkify` in your environment decides legality, and raw-choice mode lets you deliberately exercise invalid inputs.

The event log shows launch outcomes, weapon hit-roll outcomes, and, in omniscient view, changed state fields. The exact sampled uniform numbers are not available because the environment does not return them. A successful weapon roll does not necessarily confirm damage or destruction.

## Replay

**Export replay** downloads JSON containing the initial deployment, seed, configuration, board matrices, an engine-file hash, and accepted commands. It contains information from both teams. Undo removes the abandoned future from the export. Rejected commands are not recorded.

**Import replay** re-executes commands using the actual environment. Configuration and engine-file mismatches are rejected. Import is transactional: a failed import leaves the current game unchanged. Repeatability across different JAX versions/devices is not guaranteed; use the same software/runtime for strict comparisons.

These logs are suitable inputs for a later `visualization/replay/` renderer. MP4 rendering is not implemented in this GUI package.

## Checks performed

Python syntax, frontend JavaScript syntax/geometry, surgical environment preparation, controller transaction/replay behaviour, and serialization/perspective checks were exercised locally. Environment arithmetic used a NumPy adapter because JAX, FastAPI, and Uvicorn are unavailable in the execution environment. Full JAX/WebSocket integration must therefore be verified in your existing project environment. The server never substitutes mock game rules when real dependencies are unavailable.

# Training changes (PPO baseline)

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

## Learning curves (`scripts/learning_curve.py`)

For a normal (non-PBT) training run, `python -m scripts.learning_curve --run y26_w48/03_Thursday/005`
(from the MERLIN folder; `--run latest`, the default, takes the run with the newest checkpoint)
freezes the BLUE and RED agents of the `frozen epochs` (default 100, 500, 1000, 2000, 4000). The run
path counts from `runs/<method>`, where `method` is set in the script (default `ppo_baseline`) or
with `--method ataraxos`; `latest` then searches that method only. `--method none` looks in both
`runs/ppo_baseline` and `runs/ataraxos` (an error if the folder exists in both). Each
frozen agent then plays the other team's agents from epochs 0, 100, 200, ... up to the largest
frozen epoch, 128 games per match. Frozen BLUE at E against RED at e is the match BLUE(E) vs RED(e).
A match that is in both lists, such as BLUE(500) vs RED(2000), is played once. Each match has its own
evaluation key, built from the seed and both epochs, so its result does not depend on which other
matches run. With the defaults that is 385 matches.

The run needs a checkpoint at each of those epochs. `train_agents.py` saves every 10 epochs, so
this is met. For a run that was resumed into a new folder, pass both folders (`--run A B`); for an
epoch saved in both, the later folder wins. The agents are built from the run's own saved configs.
Seed, batch size, chunk steps, max steps and top p come from the run's `evaluation` settings unless
set in the script.

Results go to `<run>/learning_curve/`:

- `learning_curve.csv`: one row per frozen team, frozen epoch and opponent epoch, with the frozen
  team's win rate over finished games, a 95% Wilson interval, wins, finished games and unfinished
  games.
- `learning_curve.json`: the same data as `curves[team][frozen epoch]`.
- `learning_curve_values.tex`: the same data as `\val{...}` macros for the paper, in the same format
  as `pbt_values.tex` (see below). `curve.<TEAM>.<frozen epoch>.<opponent epoch>.win_rate`, `.ci_low`
  and `.ci_high` are in %, and `.wins`, `.completed` and `.unfinished` are counts.
  `curve.<TEAM>.<frozen epoch>.mean_win_rate` is the mean over all opponents, for example
  `\val{ppo.curve.BLUE.4000.mean_win_rate}`. The file also holds the evaluation settings
  (`curve.games`, `curve.max_steps`, ...) and the run's settings (`curve.run.*`, `curve.ppo.*`,
  `curve.opt_action.*`, ...), read from the config files the run's methods loaded: for an ataraxos
  run its own `ppo.yml` and `params_*.yml` (before 2026-11-30 these were always the ppo_baseline
  files). In a mixed pairing the per-network files get a team level, e.g. `curve.params_action.BLUE.*`.
- `matches.jsonl`: one row per match, written as soon as the match finishes. A rerun skips the
  matches already in it, so an interrupted evaluation continues. The settings it ran with are in
  `settings.json`, and a rerun with other settings stops with an error.

## Ataraxos method (`methods/ataraxos`)

This method is inspired by Ataraxos, the Stratego agent of Sokota et al., "Superhuman AI for Stratego
Using Self-Play Reinforcement Learning and Test-Time Search" (arXiv 2511.07312, App. D). Only its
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

## Best responses (`scripts/best_response.py`)

`python -m scripts.best_response --run y26_w48/03_Thursday/005` (or `--run latest`; add
`--method ataraxos` for an ataraxos run, as for learning curves) measures how
exploitable a normal training run's agents are. It does this for each of the `epochs` (default 100,
500, 1000, 2000, 4000):

1. Both teams' agents of that epoch are frozen.
2. BLUE alone continues normal PPO training against the frozen RED for `response epochs` (default
   500). Separately, RED trains against the frozen BLUE.
3. Both kinds of training update the action and deployment policies. They start from that epoch's
   checkpoint, including its optimizer state, and use the run's own saved configs and
   `run_config.yml`.

With the defaults that is 10 responses. The trainer supports this through the run config key
`train teams` (default `[BLUE, RED]`); the other team keeps its parameters. The evaluation checks
that the frozen side did not change.

Each response is evaluated against its frozen opponent before and after training, 128 games each,
from the responding team's point of view:

- wins, ties and losses;
- score = wins + ties / 2, and score / games.

The game itself has no draw. A tie here is a game that has not finished within the evaluation's
`max steps`. The before and after measurements of an epoch use the same evaluation key.

Each response is a separate process, started like the population members (see above): `parallel`,
`member memory gib` and `member gpu memory gib`, with the same staggered starts and restarts.
Each job's output goes to its `train.log`; the terminal repeats every epoch summary line from it
(every `print dictionary` interval) with the job's name, its target epoch and the estimated time
left. Population members report the same way. With `parallel` > 1 each job is capped at `member gpu
memory gib`; a job that needs more fails with `RESOURCE_EXHAUSTED: Out of memory`, so lower
`parallel` (1 = no cap) or raise the cap.
Results go to `<run>/best_response/`:

- `best_response.csv` and `best_response.json`: one row per epoch and team.
- `best_response_values.tex`: the same as `\val{...}` macros:
  - `br.<TEAM>.<epoch>.before.wins`, `.ties`, `.losses` and `.score`, and the same with `after`;
  - `.win_rate`, `.tie_rate`, `.loss_rate` and `.score_rate` in %;
  - `br.<TEAM>.<epoch>.score_rate_change` in percentage points, for example
    `\val{ata.br.RED.1000.score_rate_change}`;
  - the settings, as `br.response_epochs`, `br.games`, `br.run.*`, `br.ppo.*`, and so on.
- `epoch_EEEEE_TEAM/`: one folder per response, with its `train.log`.

A response saves a checkpoint every `checkpoint interval` epochs (default 100). A rerun skips
finished responses and continues unfinished ones from their newest checkpoint. Afterwards, only the
final checkpoint of each response is kept, since each one is about 300 MB.

## Game statistics (`scripts/game_statistics.py`)

`python -m scripts.game_statistics --method ataraxos --run y26_w48/06_Sunday/001` plays new games
(default 1024) between both teams' agents at each of the `epochs` (default 100, 200, 500, 2000, 4000;
`"latest"` = the newest checkpoint; the trained weights, `"weights": "current"`) with `top p` = 0.95 (set in the script, or `--top-p`), and reports per game how
the agents use their sensors and weapons:

- for every use: the mean number of uses per game (95% interval) and the mean round of the first use. BLUE: LFAS, MTLS, Merlin and Wildcat launch attempts and successful launches, search and
  reclassification dips, Stingray from Merlin (HOVERTAC: on the Merlin's own dip contact; INFOTAC: on
  a contact of a frigate's LFAS or the other Merlin) and from Wildcat (always INFOTAC). RED:
  periscope and active sonar (per submarine type and combined), Kilo and Akula torpedoes, cruise
  missiles, snorting, WSM communications broadcasts, mast/snorkel exposures;
- reclassification dips: contacts in reach, reclassified as Sub or NonSub, still PossSub, and the
  resolved share; RED sensor results: % of games where the periscope (also: the MEU) and active sonar
  found a BLUE ship, and the share of uses that did;
- detections: riser (mast/snorkel) and SLAMEYE detections and their rates per exposure and per cruise
  missile launch, and LFAS uses and search dips that detected a submarine;
- launch success, HOVERTAC share, and per weapon the shots that damaged a unit and the units sunk by
  type (NonSubs included);
- P(Kilo sunk), P(Akula sunk), NonSubs, frigates, Wave Class RFAs and merchant vessels sunk per game,
  aircraft lost to fuel or a lost host ship, and the outcome (win, MEU eliminated, out of time, rounds).

Events are recorded inside the rollout through its per-step shaping hook with weight 0, so play is
unchanged. Each step holds one decision, so damage in a step is credited to that step's weapon; the
script warns if damage ever appears in a step without a weapon. Games that do not finish within
`max steps` are left out and reported. Results go to `<run>/game_statistics[_average]/`: per epoch
`epoch_EEEEE/summary.csv`, `summary.json` (one row per statistic) and `games.csv` (every count per
game); over all epochs `summary.csv` (with an epoch column), `summary.json` and
`game_statistics_values.tex` (`\val{<method>.stats.<epoch>.<key>}`, e.g.
`\val{ata.stats.4000.lfas.per_game}`, `\val{ppo.stats.500.rate.hovertac_share}`,
`\val{ata.stats.2000.kill.kilo.probability}`; rates in %). All epochs play the same game seed, and
the game collector is compiled once. A rerun skips epochs already played with the same settings.

## Cross-play between the methods (`scripts/method_cross_play.py`)

`python -m scripts.method_cross_play --ppo y26_w48/03_Thursday/005 --ata y26_w48/06_Sunday/001` plays
a PPO run against an Ataraxos run (default `latest` of each). At each of the `epochs` (default 100,
200, 500, 2000, 4000), agents of that same epoch play four matches of 1024 games with `top p` 0.95:
PPO BLUE vs Ataraxos RED, Ataraxos BLUE vs PPO RED, and each method's BLUE against its own RED. Both
runs need a checkpoint at every epoch, and must have been trained with the same game rules
(`configs/environment`).

Results go to `runs/method_cross_play/ppo_<run>__ata_<run>/`: `method_cross_play.csv` and `.json` (one
row per match), `matches.jsonl` (a rerun plays only the matches missing for its settings) and
`method_cross_play_values.tex`. In its keys the part after `@` is `<BLUE>-<RED>`, or one tag for a
method against itself. All rates are in % over finished games, with `.ci_low` and `.ci_high`:

| Key | Meaning |
|---|---|
| `\val{ppo-ata.cross.4000.blue_win_rate}` | PPO BLUE vs Ataraxos RED: BLUE wins (`.red_win_rate`: RED wins) |
| `\val{ata-ppo.cross.4000.blue_win_rate}` | Ataraxos BLUE vs PPO RED: BLUE wins |
| `\val{ppo.cross.4000.blue_win_rate}`, `\val{ata.cross...}` | that method's BLUE vs its own RED |
| `\val{ata.cross.4000.head_to_head}`, `\val{ppo.cross...}` | the method's win rate over both cross-play directions |

## Values for the paper (`pbt_values.tex`)

After every generation, the population search rewrites `runs/pbt/<run>/pbt_values.tex`. It holds one
`\csname` macro per value:

```tex
\expandafter\gdef\csname val@ppo.pbt.learning_rate.BLUE\endcsname{\ensuremath{2.5235 \times 10^{-5}}}
```

Every key in every values file (`pbt_values.tex`, `learning_curve_values.tex`,
`best_response_values.tex`, `game_statistics_values.tex`, `method_cross_play_values.tex`) starts with the run's method tag: `ppo`
(PPO baseline) or `ata` (Ataraxos), so values of both methods can be loaded into one paper. A run
with different methods per team gets `<BLUE tag>-<RED tag>`, e.g. `ata-ppo`. The keys in the table
below are written without the tag. Values files written before 2026-12-01 have no tag.

Use it in the paper with

```tex
\input{pbt_values.tex}
\newcommand{\val}[1]{\ifcsname val@#1\endcsname\csname val@#1\endcsname
  \else\textbf{??\detokenize{#1}}\fi}
...
$\eta_{\mathrm{BLUE}} = \val{ppo.pbt.learning_rate.BLUE}$, batch size \val{ppo.run.batch_size}
```

A missing key prints a bold `??key` instead of breaking the build. Floats have 5 significant digits,
with trailing zeros dropped. Values below 0.001 or from 10,000 up are written as
`\ensuremath{2.5235 \times 10^{-5}}`, which works both in text and inside `$...$`. Other floats stay
decimal (`0.99`, `0.0079245`, `67.188`). Integers, `true`/`false` and text are written as they are.
To change the precision, set `SIGNIFICANT_DIGITS` in `training/paper_values.py`.

| Keys | Meaning |
|---|---|
| `pbt.<setting>` (`learning_rate.BLUE`, `entropy_coefficient.RED`, ...) | the current best member's tuned settings |
| `pbt.score`, `pbt.win_rate.BLUE`, `pbt.win_rate.RED` | its cross-play score; win rates in % |
| `pbt.generation`, `pbt.epoch`, `pbt.member` | when and in which slot it was best |
| `pbt.gNNN.<setting>`, `pbt.gNNN.member`, `pbt.gNNN.score`, ... | the winner's ancestry: the settings its checkpoint chain trained with at generation NNN (a PBT schedule). This ancestor need not have ranked first in generation NNN |
| `pbt.best.gNNN.<setting>`, `pbt.best.gNNN.member`, `pbt.best.gNNN.score`, ... | the member that ranked first in generation NNN (since 2026-11-29) |
| `pbt.base.<setting>` | the starting value of each tuned setting |
| `pbt.members`, `pbt.generations`, `pbt.epochs_per_generation`, ... | the search setup |
| `ppo.*`, `opt_action.*`, `opt_deploy.*`, `params_action.*`, `params_deploy.*` | fixed settings from the method configs, read once when the run starts |
| `run.*` | the run config (`run.batch_size`, `run.rollout_steps`, `run.evaluation.games`, ...); spaces become `_` |

`best.json` also holds the winner's ancestry (`lineage`).
