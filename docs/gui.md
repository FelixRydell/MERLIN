# Debug GUI

A local, solo debug interface in the browser: one person controls both BLUE and RED. Every accepted action calls the real environment (`Merlin_Env`); the browser does not implement a second game engine.

## Run

Install the GUI dependencies once (`pip install fastapi uvicorn`), then run from the repository root:

```bash
python -m uvicorn source.project.visualization.gui.server:app --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000>. Run one worker: debug sessions are process-local and disappear when the server restarts. Avoid auto-reload if you want to keep a session.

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

The UI offers action codes; it does not claim all offered actions are currently legal. Movement highlighting and target filtering are conveniences. `checkify` in the environment decides legality, and raw-choice mode lets you deliberately exercise invalid inputs.

The event log shows launch outcomes, weapon hit-roll outcomes, and, in omniscient view, changed state fields. The exact sampled uniform numbers are not available because the environment does not return them. A successful weapon roll does not necessarily confirm damage or destruction.

## Replay

**Export replay** downloads JSON containing the initial deployment, seed, configuration, board matrices, an engine-file hash, and accepted commands. It contains information from both teams. Undo removes the abandoned future from the export. Rejected commands are not recorded.

**Import replay** re-executes commands using the actual environment. Configuration and engine-file mismatches are rejected. Import is transactional: a failed import leaves the current game unchanged. Repeatability across different JAX versions/devices is not guaranteed; use the same software/runtime for strict comparisons.

The GUI does not render MP4 files. For MP4 replays of trained agents, use `scripts/visualize_game.py` (see the [README](../README.md#replay-videos)).
