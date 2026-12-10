#!/usr/bin/env python
"""
Local control app: VM on/off, explorer container, SSH tunnel, live logs — and the UI.

Runs on the laptop (no TensorFlow needed) at http://127.0.0.1:8700. The UI talks
to this app for everything that touches the VM itself, and to the explorer API
(explorer/server.py) through the tunnel at localhost:8765.

Every gcloud/docker command goes through gcloud_helpers (sourced with bash), so
the instance name, zone, image and the canonical bind-mount list stay defined in
one place. run_remote's DOCKER_EXTRA_ARGS hook adds the port publish and the GPU
memory-growth flag without copying its mount list.

VM start/stop are billing decisions: the UI asks for confirmation on every
click, and stop refuses (unless forced) while a replica job is running.

USAGE
    python -m explorer.control            # opens the browser
    python -m explorer.control --no-browser --port 8700
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
import webbrowser

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CONTAINERS = {"explorer": "ip3g-explorer", "replica": "ip3g-replica", "training": "ip3g"}
APP_ROOT = "/app/output/diffusion/diagnostic/rnaseqdb"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def helper_vars():
    """INSTANCE_NAME / zone / project, read from gcloud_helpers itself."""
    out = subprocess.run(
        ["bash", "-c", 'source gcloud_helpers >/dev/null 2>&1; '
                       'printf "%s\\n" "$INSTANCE_NAME" "$GCLOUD_INSTANCE_ZONE" '
                       '"$GCLOUD_PROJECT_NAME"'],
        cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    return {"instance": out[0], "zone": out[1], "project": out[2]}


class ActionLog:
    """Ring buffer of the control app's own command output, read by an SSE stream."""

    def __init__(self, keep=2000):
        self.lines = collections.deque(maxlen=keep)
        self.seq = 0
        self.lock = threading.Lock()

    def add(self, text):
        with self.lock:
            for line in text.rstrip("\n").split("\n"):
                self.seq += 1
                self.lines.append((self.seq, time.strftime("%H:%M:%S"), line))

    def since(self, seq):
        with self.lock:
            return [entry for entry in self.lines if entry[0] > seq]


class Controller:
    def __init__(self, args):
        self.args = args
        self.vars = helper_vars()
        self.log = ActionLog()
        self.action = None            # name of the running action, if any
        self.closing = threading.Event()  # set on Ctrl+C; the event streams end on it
        self.action_lock = threading.Lock()
        self.tunnel: subprocess.Popen | None = None
        self._vm_cache = (0.0, None)

    # ---- shell plumbing ------------------------------------------------------------
    def ssh_argv(self, command):
        v = self.vars
        return ["gcloud", "compute", "ssh", v["instance"], f"--zone={v['zone']}",
                f"--project={v['project']}", f"--command={command}"]

    def run(self, argv_or_bash, env=None, timeout=None):
        """Run one command, streaming every line into the action log."""
        if isinstance(argv_or_bash, str):
            argv = ["bash", "-c", f"source gcloud_helpers >/dev/null && {argv_or_bash}"]
            self.log.add(f"$ {argv_or_bash}")
        else:
            argv = argv_or_bash
            self.log.add("$ " + " ".join(shlex.quote(a) for a in argv))
        proc = subprocess.Popen(argv, cwd=REPO, env={**os.environ, **(env or {})},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, bufsize=1)
        for line in proc.stdout:
            self.log.add(line)
        code = proc.wait(timeout=timeout)
        self.log.add(f"[exit {code}]")
        return code

    def start_action(self, name, fn):
        with self.action_lock:
            if self.action:
                raise HTTPException(409, f"'{self.action}' is still running")
            self.action = name

        def body():
            try:
                fn()
            except Exception as exc:          # reported in the log pane
                self.log.add(f"[{name} failed: {type(exc).__name__}: {exc}]")
            finally:
                self.action = None
                self._vm_cache = (0.0, None)
        threading.Thread(target=body, daemon=True).start()
        return {"started": name}

    # ---- VM --------------------------------------------------------------------------
    def vm_status(self, max_age=8.0):
        at, cached = self._vm_cache
        if cached and time.time() - at < max_age:
            return cached
        v = self.vars
        try:
            res = subprocess.run(
                ["gcloud", "compute", "instances", "describe", v["instance"],
                 f"--zone={v['zone']}", f"--project={v['project']}",
                 "--format=json(status,lastStartTimestamp,machineType)"],
                capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            # A slow gcloud is a status, not a server error: the page keeps polling.
            status = {"status": "UNKNOWN", "error": "gcloud describe timed out after 60 s"}
            self._vm_cache = (time.time(), status)
            return status
        if res.returncode != 0:
            status = {"status": "UNKNOWN", "error": res.stderr.strip()[-400:]}
        else:
            d = json.loads(res.stdout)
            status = {"status": d.get("status"), "lastStartTimestamp": d.get("lastStartTimestamp"),
                      "machineType": (d.get("machineType") or "").rsplit("/", 1)[-1]}
        self._vm_cache = (time.time(), status)
        return status

    def containers(self):
        try:
            res = subprocess.run(self.ssh_argv(
                "sudo docker ps -a --format '{{.Names}}\t{{.Status}}\t{{.RunningFor}}'"),
                capture_output=True, text=True, timeout=90, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "ssh docker ps timed out after 90 s")
        if res.returncode != 0:
            raise HTTPException(502, res.stderr.strip()[-400:] or "ssh failed")
        rows = []
        for line in res.stdout.strip().splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                rows.append({"name": parts[0], "status": parts[1], "age": parts[2],
                             "running": parts[1].startswith("Up")})
        return rows

    def vm_start(self):
        v = self.vars
        if self.run(["gcloud", "compute", "instances", "start", v["instance"],
                     f"--zone={v['zone']}", f"--project={v['project']}"]) != 0:
            return
        self.log.add("waiting for SSH (up to 5 minutes)...")
        deadline = time.time() + 300
        while time.time() < deadline:
            try:
                res = subprocess.run(self.ssh_argv("echo ready"), capture_output=True,
                                     text=True, stdin=subprocess.DEVNULL, timeout=60)
            except subprocess.TimeoutExpired:
                continue   # sshd not answering yet; same as a failed attempt
            if res.returncode == 0 and "ready" in res.stdout:
                self.log.add("VM is up and accepting SSH.")
                return
            time.sleep(10)
        self.log.add("SSH did not come up within 5 minutes.")

    def vm_stop(self):
        self.stop_tunnel()
        v = self.vars
        self.run(["gcloud", "compute", "instances", "stop", v["instance"],
                  f"--zone={v['zone']}", f"--project={v['project']}"])

    # ---- containers ----------------------------------------------------------------
    def server_start(self, replica):
        script = "explorer/server.py --host 0.0.0.0"
        if replica:
            script += f" --replica {replica}"
        env = {"RUN_DATASET": "rnaseqdb", "CONTAINER_NAME": CONTAINERS["explorer"],
               "DOCKER_EXTRA_ARGS": f"-p 127.0.0.1:{self.args.api_port}:8765 "
                                    "-e TF_FORCE_GPU_ALLOW_GROWTH=true"}
        self.run(f'run_remote "{script}"', env=env)

    def replica_start(self, name, guidance, max_samples):
        script = (f"diffusion/generate_synthetic_replica.py "
                  f"--checkpoint {APP_ROOT}/checkpoints/diffusion_model_ema.weights.h5 "
                  f"--mode diagnostic --split vinas --guidance-scale {guidance:g} "
                  f"--output-dir {APP_ROOT}/explorer/replica_{name}")
        if max_samples:
            script += f" --max-samples {int(max_samples)}"
        env = {"RUN_DATASET": "rnaseqdb", "CONTAINER_NAME": CONTAINERS["replica"],
               "DOCKER_EXTRA_ARGS": "-e TF_FORCE_GPU_ALLOW_GROWTH=true"}
        self.run(f'run_remote "{script}"', env=env)

    def container_stop(self, key):
        self.run("stop_ip3g_container", env={"CONTAINER_NAME": CONTAINERS[key]})

    # ---- tunnel --------------------------------------------------------------------
    def tunnel_running(self):
        return self.tunnel is not None and self.tunnel.poll() is None

    def start_tunnel(self):
        if self.tunnel_running():
            return
        v = self.vars
        argv = ["gcloud", "compute", "ssh", v["instance"], f"--zone={v['zone']}",
                f"--project={v['project']}", "--", "-N",
                "-L", f"{self.args.api_port}:localhost:{self.args.api_port}",
                "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30"]
        self.log.add("$ " + " ".join(argv))
        self.tunnel = subprocess.Popen(argv, cwd=REPO, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True)
        threading.Thread(target=self._drain_tunnel, args=(self.tunnel,), daemon=True).start()

    def _drain_tunnel(self, proc):
        for line in proc.stdout:
            self.log.add(f"[tunnel] {line}")
        self.log.add(f"[tunnel exited {proc.wait()}]")

    def stop_tunnel(self):
        if self.tunnel_running():
            self.tunnel.terminate()
            try:
                self.tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.tunnel.kill()
        self.tunnel = None

    def api_health(self):
        try:
            with urllib.request.urlopen(
                    f"http://localhost:{self.args.api_port}/api/health", timeout=2) as r:
                d = json.load(r)
            return {"reachable": True, "ready": d.get("ready"), "error": d.get("error")}
        except Exception:
            return {"reachable": False}


def create_app(ctl: Controller) -> FastAPI:
    app = FastAPI(title="IP3G explorer control")

    @app.get("/local/config")
    def config():
        return {"api_base": f"http://localhost:{ctl.args.api_port}/api", **ctl.vars}

    @app.get("/local/status")
    def status(fresh: bool = False):
        vm = ctl.vm_status(max_age=0 if fresh else 8.0)
        return {"vm": vm, "action": ctl.action,
                "tunnel": {"running": ctl.tunnel_running()}, "api": ctl.api_health()}

    @app.get("/local/containers")
    def containers():
        if ctl.vm_status().get("status") != "RUNNING":
            return []
        return ctl.containers()

    @app.post("/local/vm/{op}")
    def vm(op: str, body: dict = Body(default={})):
        if op == "start":
            return ctl.start_action("start VM", ctl.vm_start)
        if op == "stop":
            if not body.get("force") and ctl.vm_status(max_age=0).get("status") == "RUNNING":
                busy = [c["name"] for c in ctl.containers()
                        if c["running"] and c["name"] in (CONTAINERS["replica"],
                                                          CONTAINERS["training"])]
                if busy:
                    raise HTTPException(409, f"still running on the VM: {', '.join(busy)}")
            return ctl.start_action("stop VM", ctl.vm_stop)
        if op == "prepare":
            return ctl.start_action("prepare VM",
                                    lambda: ctl.run("set_up_docker_image"))
        raise HTTPException(404, op)

    @app.post("/local/server/{op}")
    def server(op: str, body: dict = Body(default={})):
        if op == "start":
            replica = body.get("replica") or ""
            if replica and not all(NAME_RE.match(r) or r == "none"
                                   for r in replica.split(",")):
                raise HTTPException(400, "bad replica name")
            return ctl.start_action("start explorer server",
                                    lambda: ctl.server_start(replica))
        if op == "stop":
            return ctl.start_action("stop explorer server",
                                    lambda: ctl.container_stop("explorer"))
        raise HTTPException(404, op)

    @app.post("/local/replica/{op}")
    def replica(op: str, body: dict = Body(default={})):
        if op == "start":
            name = body.get("name", "")
            if not NAME_RE.match(name):
                raise HTTPException(400, "name: letters, digits, '_', '.', '-' only")
            try:
                guidance = float(body.get("guidance", 1.0))
                max_samples = int(body["max_samples"]) if body.get("max_samples") else None
            except (TypeError, ValueError):
                raise HTTPException(400, "guidance must be a number, max_samples an integer")
            return ctl.start_action("start replica job",
                                    lambda: ctl.replica_start(name, guidance, max_samples))
        if op == "stop":
            return ctl.start_action("stop replica job", lambda: ctl.container_stop("replica"))
        raise HTTPException(404, op)

    @app.post("/local/tunnel/{op}")
    def tunnel(op: str):
        if op == "start":
            ctl.start_tunnel()
        elif op == "stop":
            ctl.stop_tunnel()
        else:
            raise HTTPException(404, op)
        return {"running": ctl.tunnel_running()}

    @app.get("/local/actions/stream")
    async def actions_stream(request: Request, since: int = 0):
        async def events():
            seq = since
            while not ctl.closing.is_set() and not await request.is_disconnected():
                for s, ts, line in ctl.log.since(seq):
                    seq = s
                    yield f"id: {s}\ndata: {json.dumps({'t': ts, 'line': line})}\n\n"
                await asyncio.sleep(0.5)
        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/local/logs/stream")
    async def logs_stream(request: Request, container: str = "explorer", tail: int = 300):
        name = CONTAINERS.get(container)
        if name is None:
            raise HTTPException(400, f"container must be one of {list(CONTAINERS)}")
        argv = ctl.ssh_argv(f"sudo docker logs -f --tail {int(tail)} {name} 2>&1")

        async def events():
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=REPO, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            try:
                yield f"data: {json.dumps({'line': f'[streaming {name}]'})}\n\n"
                idle = 0.0
                while not ctl.closing.is_set():
                    try:
                        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.5)
                    except asyncio.TimeoutError:
                        idle += 0.5
                        if idle >= 15:
                            idle = 0.0
                            if await request.is_disconnected():
                                break
                            yield ": keepalive\n\n"
                        continue
                    idle = 0.0
                    if not raw:
                        break
                    # tqdm redraws with \r; keep only the latest frame of each line.
                    line = raw.decode(errors="replace").rstrip("\n").split("\r")[-1]
                    yield f"data: {json.dumps({'line': line})}\n\n"
                if not ctl.closing.is_set():
                    yield f"data: {json.dumps({'line': f'[log stream ended: exit {await proc.wait()}]'})}\n\n"
            finally:
                if proc.returncode is None:
                    proc.terminate()
        return StreamingResponse(events(), media_type="text/event-stream")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8700)
    p.add_argument("--api-port", type=int, default=8765,
                   help="local end of the tunnel (and the explorer API's port)")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    import uvicorn

    ctl = Controller(args)
    app = create_app(ctl)

    @app.on_event("shutdown")
    def _cleanup():
        ctl.stop_tunnel()

    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",)).start()
    print(f"IP3G explorer control at http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    # The page holds Server-Sent Event streams (action log, docker logs) open for as long
    # as it is open, and uvicorn's graceful shutdown waits for responses to finish, so
    # Ctrl+C used to hang with the socket already closed. The signal now also sets
    # ctl.closing, which ends both streams within half a second; the 2 s timeout is the
    # backstop. The shutdown hook then closes the tunnel.
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                           log_level="warning", timeout_graceful_shutdown=2))
    handle_exit = server.handle_exit

    def on_signal(sig, frame):
        ctl.closing.set()
        handle_exit(sig, frame)

    server.handle_exit = on_signal
    server.run()


if __name__ == "__main__":
    main()
