# Evaluation and paper values

The evaluation scripts and the LaTeX values files they write for the paper.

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

Each response is a separate process, started like the population members (see
[Parallel population members](training.md#parallel-population-members)): `parallel`,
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
