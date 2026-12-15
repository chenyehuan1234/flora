"""A verified SSH transport for a pre-provisioned POSIX machine.

No passwords, bootstrap installers, forwarded agents or host-key auto-enrollment.
Only this job's randomly-named working directory is managed over SFTP.
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import shutil
import time
from contextlib import suppress
from pathlib import Path

from . import peer
from .bundle import consume


def connect(b):
    import paramiko

    client = paramiko.SSHClient()
    known = os.getenv("FLORA_KNOWN_HOSTS")
    private = os.getenv("FLORA_SSH_KEY")
    if known:
        client.load_host_keys(str(Path(known).expanduser()))
    else:
        client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            hostname=b.ssh_host,
            port=b.ssh_port,
            username=b.ssh_user or None,
            key_filename=str(Path(private).expanduser()) if private else None,
            allow_agent=not private,
            look_for_keys=not private,
            timeout=15,
            banner_timeout=15,
            auth_timeout=25,
            channel_timeout=25,
        )
        client.get_transport().set_keepalive(20)
        return client
    except Exception:
        client.close()
        raise


def monitor(run, timeout, channel, sftp, folder):
    sent = set()
    limit = time.monotonic() + timeout + 180
    buf = bytearray()
    err = b""
    while True:
        if time.monotonic() > limit:
            with suppress(OSError):
                sftp.open(folder + "/kill.request", "wb").close()
            raise TimeoutError("SSH peer exceeded monitor deadline. Confirm shutdown on your host.")
        for name in ("kill.request", "pause.request"):
            if name not in sent and (run / name).is_file():
                sftp.open(folder + "/" + name, "wb").close()
                sent.add(name)
        if channel.recv_stderr_ready():
            err = (err + channel.recv_stderr(65536))[-2048:]
        if channel.recv_ready():
            buf.extend(channel.recv(65536))
            while b"\n" in buf:
                end = buf.index(10)
                line = bytes(buf[:end])
                del buf[: end + 1]
                if line.strip():
                    consume(run, json.loads(line))
            if len(buf) > 4 << 20:
                raise ValueError("Malformed peer stream")
        elif channel.exit_status_ready() and not channel.recv_stderr_ready():
            break
        else:
            time.sleep(0.06)
    code = channel.recv_exit_status()
    if code:
        raise RuntimeError(f"SSH peer exited with status {code}. " + err.decode("utf-8", "replace"))
    if buf.strip():
        raise ValueError("Incomplete peer stream")


def transfer(run, cfg, work, resume):
    b = cfg.backend
    folder = f".flora-{run.name}-{secrets.token_hex(8)}"
    args = [b.ssh_python, "-u", "peer.py", run.name, str(int(resume)), str(b.timeout)]
    command = "cd " + shlex.quote(folder) + " && exec " + shlex.join(args)
    print("INFO Verifying SSH host key", flush=True)
    with connect(b) as client, client.open_sftp() as sftp:
        sftp.get_channel().settimeout(60)
        sftp.mkdir(folder, mode=0o700)
        print(f"INFO Staging {folder} over SFTP", flush=True)
        launched = False
        returned = False
        try:

            def check(*_):
                if (run / "kill.request").is_file():
                    raise InterruptedError("Cancelled before SSH execution")

            for src, name in [(work / "input.zip", "input.zip"), (Path(peer.__file__), "peer.py")]:
                check()
                sftp.put(str(src), folder + "/" + name, callback=check, confirm=True)
            check()
            with client.get_transport().open_session(timeout=20) as channel:
                channel.settimeout(30)
                channel.exec_command(command)
                launched = True
                monitor(run, b.timeout, channel, sftp, folder)
                returned = True
            size = sftp.stat(folder + "/result.zip").st_size
            if size > shutil.disk_usage(work).free * 0.92:
                raise OSError("Insufficient local space for returned artifacts")
            sftp.get(folder + "/result.zip", str(work / "result.zip"))
        finally:
            if launched and not returned:
                with suppress(Exception):
                    sftp.open(folder + "/kill.request", "wb").close()
                print(
                    f"WARN Verify peer termination and remove {folder} on your SSH host if it remains.",
                    flush=True,
                )
            else:
                for name in ("input.zip", "peer.py", "result.zip", "pause.request", "kill.request"):
                    with suppress(Exception):
                        sftp.remove(folder + "/" + name)
                try:
                    sftp.rmdir(folder)
                except Exception:
                    print("WARN Verify cleanup of SSH staging directory " + folder, flush=True)
