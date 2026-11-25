#########################################################################################################################
## Merlin local debug server — run one worker
#########################################################################################################################

import asyncio
import json
import logging
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Merlin debug GUI")
sessions = {}
environment = None
environment_lock = asyncio.Lock()
log = logging.getLogger(__name__)
MAX_MESSAGE_BYTES = 2_000_000
MAX_SESSIONS = 16

async def get_environment():
    global environment
    async with environment_lock:
        if environment is None:
            from .controller import load_environment
            environment = await asyncio.to_thread(load_environment, os.environ.get("MERLIN_CONFIG_DIR"))
    return environment

def allowed_origin(socket):
    origin = socket.headers.get("origin", "")
    allowed = {v.strip().rstrip("/") for v in os.environ.get("MERLIN_ORIGINS", "").split(",") if v.strip()}
    # Same-origin browser connections, including SSH port forwarding, need no extra configuration.
    return origin.rstrip("/") in allowed or (
        urlsplit(origin).scheme in ("http", "https")
        and urlsplit(origin).netloc == socket.headers.get("host")
    )

@app.websocket("/ws")
async def websocket(socket: WebSocket):
    if not allowed_origin(socket):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        first = await asyncio.wait_for(socket.receive_json(), timeout=20)
        if not isinstance(first, dict):
            raise ValueError("Expected create or resume.")
        if first.get("type") == "resume":
            token = first.get("token")
            if not isinstance(token, str) or token not in sessions:
                await socket.send_json({"type": "session_expired", "message": "Session expired. Start a new debug game."})
                await socket.close(code=1000)
                return
            session = sessions[token]
        elif first.get("type") == "create":
            if len(sessions) >= MAX_SESSIONS:
                raise ValueError("Debug session limit reached. Restart the single-worker server to clear sessions.")
            from .controller import Debug_Controller
            env = await get_environment()
            token = secrets.token_urlsafe(32)
            session = {"controller": Debug_Controller(env), "view": "ALL", "lock": asyncio.Lock(), "sockets": set()}
            sessions[token] = session
        else:
            raise ValueError("Create or resume a debug session first.")
        session["sockets"].add(socket)
        await socket.send_json({"type": "session", "token": token})

        from .serialization import serialize
        async def send_state(reset_deployment: bool = False):
            state = await asyncio.to_thread(serialize, session["controller"], session["view"])
            for connection in list(session["sockets"]):
                try:
                    await asyncio.wait_for(connection.send_json({"type": "state", "state": state, "reset_deployment": reset_deployment}), timeout=5)
                except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
                    session["sockets"].discard(connection)

        async with session["lock"]:
            await send_state()
        while True:
            text = await socket.receive_text()
            if len(text.encode()) > MAX_MESSAGE_BYTES:
                await socket.send_json({"type": "error", "message": "Message exceeds 2 MB."})
                continue
            async with session["lock"]:
                try:
                    command = json.loads(text)
                    if not isinstance(command, dict):
                        raise ValueError("Expected a command object.")
                    if command.get("type") == "view":
                        if command.get("perspective") not in ("ALL", "BLUE", "RED", "TURN"):
                            raise ValueError("Unknown perspective.")
                        session["view"] = command["perspective"]
                    elif command.get("type") == "export":
                        replay = session["controller"].export_replay()
                        await socket.send_json({"type": "replay", "replay": replay})
                        continue
                    elif command.get("type") == "template":
                        await asyncio.to_thread(session["controller"].begin_deployment)
                        await send_state(reset_deployment=True)
                        continue
                    else:
                        if command.get("revision") != session["controller"].revision:
                            raise ValueError("State changed. Use the latest displayed board.")
                        await asyncio.to_thread(session["controller"].dispatch, command)
                    await send_state()
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    await socket.send_json({"type": "error", "message": str(exc)})
                except Exception:
                    log.exception("Merlin environment action failed")
                    await socket.send_json({"type": "error", "message": "Environment error. The Python traceback is in the server terminal."})
    except (ValueError, asyncio.TimeoutError, ImportError) as exc:
        await socket.send_json({"type": "error", "message": str(exc) or "Connection timed out."})
        await socket.close(code=1008)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("Could not initialise Merlin debug session")
        await socket.send_json({"type": "error", "message": "Could not initialise the environment. See the server terminal."})
        await socket.close(code=1011)
    finally:
        if "session" in locals():
            session["sockets"].discard(socket)

@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")

@app.get("/config.js")
def config():
    return FileResponse(ROOT / "static/config.js", media_type="application/javascript")

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
