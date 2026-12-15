"""One durable serial training lane; short analysis/indexing workers get separate slots."""

from __future__ import annotations

import logging
import threading
import time

import psutil
from filelock import FileLock

from engine.jobs import Task, job_dir
from engine.runners.local import LocalRunner, cli_process
from engine.store import (
    data_dir,
    home,
    new_id,
    read_config,
    read_json,
    run_dir,
    snapshot,
    state,
    write_json,
)

from ..contracts import JobState, QueueEntry, Start
from ..db.metadata import Registry
from .records import exists
from .sweeps import Search

log = logging.getLogger("flora.queue")


def runner_for(cfg):
    if cfg.backend.kind == "local":
        return LocalRunner()
    from engine.runners.remote import runner_for_backend

    return runner_for_backend(cfg.backend.kind)


def authorize(cfg, trust):
    if (cfg.model.provider == "custom" or cfg.augment.hook) and not trust:
        raise ValueError("Confirm that you trust this local Python code before running it")


def checked_pid(pid, created, id_):
    try:
        p = psutil.Process(pid)
        cmd = p.cmdline()
        return (
            p
            if abs(p.create_time() - created) < 0.01
            and id_ in cmd
            and "engine" in cmd
            and ("worker" in cmd or "remote" in cmd)
            else None
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
        return None


class Attached:
    """Recovered after control-plane restart. Never send a signal to a reused PID."""

    def __init__(self, pid, created, id_):
        self.pid = pid
        self.created = created
        self.key = id_

    def poll(self):
        return None if checked_pid(self.pid, self.created, self.key) else 0


class Controller:
    def __init__(self):
        home().mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop_flag = threading.Event()
        self.updating = False
        self.active = {}
        self.background = {}
        self.exclusive = FileLock(str(home() / ".controller.lock"), timeout=0, thread_local=False)
        self.exclusive.acquire()
        self.db = Registry(home() / "db.sqlite")
        self.boot_job = None
        self.recover()
        self.search = Search(self)
        self.pending = []
        if not (data_dir("digits") / "manifest.json").exists():
            self.boot_job = self.submit_job(Task(kind="init")).id
        self.thread = threading.Thread(target=self.tick, name="flora-worker-monitor", daemon=True)
        self.thread.start()

    def recover(self):
        for rid, info in self.db.all("queue").items():
            run = run_dir(rid)
            s = read_json(run / "state.json", {}).get("status")
            if s == "queued" and not info.get("pid"):
                continue
            if s in {"queued", "running", "pausing"}:
                if info.get("pid") and checked_pid(info["pid"], info["created"], rid):
                    self.active[rid] = (
                        runner_for(read_config(run / "config.yaml")),
                        Attached(info["pid"], info["created"], rid),
                    )
                    continue
                state(run, "interrupted", "Controller restarted. Check last checkpoint.", pid=None)
            self.db.remove("queue", rid)
        for p in (home() / "jobs").glob("*/state.json"):
            if read_json(p).get("status") in {"running", "queued"}:
                state(
                    p.parent, "interrupted", "Job interrupted; retry to reuse partial files.", pid=None
                )

    def close(self):
        self.stop_flag.set()
        self.thread.join(timeout=5)
        with self.lock:
            for id_, (runner, proc) in self.active.items():
                if proc.poll() is None:
                    runner.pause(run_dir(id_))
            for id_, proc in self.background.items():
                if proc.poll() is None:
                    LocalRunner().kill(job_dir(id_), proc)
            self.db.close()
            self.exclusive.release()

    def can_update(self):
        return not (
            self.updating or self.active or self.pending or self.background or self.db.all("queue")
        )

    def submit(self, request: Start, meta=None, run_id=None):
        cfg = request.config
        authorize(cfg, request.trust_code)
        if cfg.backend.kind != "local" and not request.confirm_remote:
            raise ValueError("Confirm remote transfer and potential charges")
        with self.lock:
            if self.updating:
                raise ValueError("Flora is restarting for an update.")
            run = snapshot(cfg, run_id)
            info = {"queued": time.time(), "resume": False, **(meta or {})}
            self.db.put("queue", run.name, info)
            self.db.put(
                "runs", run.name, {"name": cfg.name, "dataset": cfg.dataset, "created": info["queued"]}
            )
            return run

    def submit_job(self, task: Task, trust=False):
        if task.config:
            authorize(task.config, trust)
        if task.run:
            authorize(read_config(exists(task.run) / "config.yaml"), trust)
        with self.lock:
            if self.updating:
                raise ValueError("Flora is restarting for an update.")
            p = job_dir(new_id("j"))
            p.mkdir(parents=True)
            write_json(p / "request.json", task.model_dump(mode="json"))
            state(p, "queued")
            self.db.put("jobs", p.name, {"kind": task.kind, "queued": time.time()})
            self.pending.append(p.name)
            return self.job(p.name)

    def job(self, id_):
        d = job_dir(id_)
        if not (d / "state.json").exists():
            raise FileNotFoundError("Job not found")
        return JobState(
            id=id_,
            state=read_json(d / "state.json"),
            kind=self.db.get("jobs", id_, {})["kind"],
            progress=read_json(d / "progress.json", {}),
            result=read_json(d / "result.json"),
            error=read_json(d / "error.json"),
        )

    def cancel_job(self, id_):
        with self.lock:
            if id_ in self.pending:
                self.pending.remove(id_)
            elif id_ in self.background:
                proc = self.background[id_]
                if proc.poll() is not None:
                    return self.job(id_)
                LocalRunner().kill(job_dir(id_), proc)
                proc.wait(timeout=10)
                self.background.pop(id_)
            else:
                return self.job(id_)
            state(job_dir(id_), "stopped", "Cancelled. Retry to reuse partial files.", pid=None)
            return self.job(id_)

    def queue_view(self):
        with self.lock:
            rows = []
            position = 0
            order = sorted(
                self.db.all("queue").items(), key=lambda kv: (kv[0] not in self.active, kv[1]["queued"])
            )
            for rid, _ in order:
                try:
                    run = exists(rid)
                    active = rid in self.active
                    if not active and read_json(run / "state.json")["status"] != "queued":
                        continue
                    if not active:
                        position += 1
                    rows.append(
                        QueueEntry(
                            id=rid,
                            name=read_config(run / "config.yaml").name,
                            active=active,
                            position=None if active else position,
                        )
                    )
                except (OSError, ValueError, KeyError):
                    continue
            return rows

    def remove_waiting(self, rid):
        with self.lock:
            run = exists(rid)
            if rid in self.active or read_json(run / "state.json")["status"] != "queued":
                raise ValueError("This run is no longer waiting. Open the run to manage it.")
            if self.db.get("queue", rid) is None:
                raise ValueError("This run is no longer waiting. Open the run to manage it.")
            self.db.remove("queue", rid)
            state(run, "stopped", "Removed from queue")

    def control(self, rid, action, confirm=False, trust=False):
        with self.lock:
            run = exists(rid)
            self.reap()
            mode = read_json(run / "state.json")["status"]
            cfg = read_config(run / "config.yaml")
            if action == "resume" and mode == "paused" and rid in self.active:
                proc = self.active[rid][1]
                if hasattr(proc, "wait"):
                    proc.wait(timeout=10)
                self.reap()
            if action == "resume":
                if (
                    rid in self.active
                    or mode not in {"paused", "failed", "stopped", "interrupted"}
                    or not (run / "ckpts/last.pt").is_file()
                ):
                    raise ValueError("Resume requires a stopped run with last.pt")
                authorize(cfg, trust)
                if cfg.backend.kind != "local" and not confirm:
                    raise ValueError("Confirm remote transfer and potential charges")
                (run / "pause.request").unlink(missing_ok=True)
                state(run, "queued", pid=None)
                self.db.put("queue", rid, {"queued": time.time(), "resume": True})
            elif action == "kill" and mode == "queued" and rid not in self.active:
                self.db.remove("queue", rid)
                state(run, "stopped", "Removed from queue")
            elif action in ("kill", "pause") and rid in self.active:
                runner, proc = self.active[rid]
                if action == "pause":
                    runner.pause(run)
                    # A state transition is owned by the worker. Don't race a completed checkpoint.
                else:
                    runner.kill(run, proc)
                    if hasattr(proc, "wait"):
                        proc.wait(timeout=10)
                    state(run, "stopped", "Terminated by user", pid=None)
                    self.active.pop(rid, None)
                    self.db.remove("queue", rid)
            else:
                raise ValueError("Run is not active or action invalid")

    def reap(self):
        for rid, (_, proc) in list(self.active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            run = run_dir(rid)
            s = read_json(run / "state.json")
            if s["status"] in {"running", "queued", "pausing"}:
                state(run, "failed", f"Training worker exited ({rc}); inspect logs", pid=None)
            self.active.pop(rid)
            self.db.remove("queue", rid)
        for jid, proc in list(self.background.items()):
            rc = proc.poll()
            if rc is None:
                continue
            d = job_dir(jid)
            if read_json(d / "state.json")["status"] in {"queued", "running"}:
                state(d, "failed", f"Analysis worker exited ({rc})", pid=None)
            self.background.pop(jid)

    def launch(self):
        if not self.active:
            for rid, meta in sorted(self.db.all("queue").items(), key=lambda kv: kv[1]["queued"]):
                run = run_dir(rid)
                try:
                    runner = runner_for(read_config(run / "config.yaml"))
                    proc = runner.start(run, meta.get("resume", False))
                    self.active[rid] = (runner, proc)
                    meta.update(pid=proc.pid, created=psutil.Process(proc.pid).create_time())
                    self.db.put("queue", rid, meta)
                except Exception as exc:
                    state(run, "failed", str(exc), pid=None)
                    self.db.remove("queue", rid)
                break
        while len(self.background) < 2 and self.pending:
            jid = self.pending.pop(0)
            d = job_dir(jid)
            try:
                self.background[jid] = cli_process(["job", jid], d / "worker.log")
            except Exception as exc:
                state(d, "failed", str(exc), pid=None)

    def tick(self):
        while not self.stop_flag.is_set():
            try:
                with self.lock:
                    self.reap()
                    self.search.tick()
                    self.launch()
            except Exception:
                log.exception("Scheduler tick failed")
            self.stop_flag.wait(0.15)
