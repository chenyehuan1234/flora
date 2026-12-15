"""Disposable loopback SSH. No system SSH configuration or personal key is used."""

import os
import re
import shlex
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from engine.config import Augment, Compute, RunConfig
from engine.runners import peer
from engine.runners.remote import dispatch
from engine.store import read_json, snapshot

paramiko = pytest.importorskip("paramiko")
ROOT = r"\.flora-[a-zA-Z0-9_-]+"
FILE = ROOT + r"/(input\.zip|peer\.py|pause\.request|kill\.request|result\.zip)"


class Sandbox(paramiko.SFTPServerInterface):
    def __init__(self, server, *args, **kwargs):
        super().__init__(server, *args, **kwargs)
        self.root = server.root

    def _path(self, name):
        assert re.fullmatch(ROOT, name) or re.fullmatch(FILE, name)
        return self.root / name

    def _call(self, op, path):
        try:
            return op(self._path(path))
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def mkdir(self, path, attr):
        return self._call(lambda p: p.mkdir(mode=0o700) or paramiko.SFTP_OK, path)

    def rmdir(self, path):
        return self._call(lambda p: p.rmdir() or paramiko.SFTP_OK, path)

    def remove(self, path):
        return self._call(lambda p: p.unlink() or paramiko.SFTP_OK, path)

    def stat(self, path):
        return self._call(lambda p: paramiko.SFTPAttributes.from_stat(p.stat()), path)

    def open(self, path, flags, attr):
        assert re.fullmatch(FILE, path)

        def create(p):
            h = paramiko.SFTPHandle(flags)
            if flags & os.O_WRONLY:
                h.writefile = p.open("wb")
            else:
                h.readfile = p.open("rb")
            return h

        return self._call(create, path)


class Peer(paramiko.ServerInterface):
    def __init__(self, root, key):
        self.root = root
        self.key = key

    def check_auth_publickey(self, username, key):
        if username == "fixture" and key == self.key:
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def get_allowed_auths(self, username):
        return "publickey"

    def check_channel_request(self, kind, chanid):
        return (
            paramiko.OPEN_SUCCEEDED
            if kind == "session"
            else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED
        )

    def check_channel_exec_request(self, channel, command):
        tokens = shlex.split(command.decode("ascii"))
        assert len(tokens) == 10 and tokens[0] == "cd" and re.fullmatch(ROOT, tokens[1])
        assert tokens[2:7] == ["&&", "exec", sys.executable, "-u", "peer.py"]
        assert (
            re.fullmatch("[A-Za-z0-9_-]+", tokens[7]) and tokens[8] in ("0", "1") and tokens[9] == "120"
        )
        directory = self.root / tokens[1]
        assert (directory / "peer.py").read_bytes() == Path(peer.__file__).read_bytes()

        def run():
            with subprocess.Popen(
                [sys.executable, "-u", "peer.py", *tokens[7:]],
                cwd=directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
            ) as proc:
                for line in proc.stdout:
                    channel.sendall(line)
                error = proc.stderr.read()
                if error:
                    channel.sendall_stderr(error)
                channel.send_exit_status(proc.wait(timeout=125))
                channel.shutdown_write()

        threading.Thread(target=run, daemon=True).start()
        return True


@contextmanager
def server(tmp_path, monkeypatch, trusted):
    public = paramiko.RSAKey.generate(2048)
    client = paramiko.RSAKey.generate(2048)
    key = tmp_path / "key"
    client.write_private_key_file(str(key))
    root = tmp_path / "peer"
    root.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        hosts = tmp_path / "known_hosts"
        hosts.write_text(
            f"[127.0.0.1]:{port} {public.get_name()} {public.get_base64()}\n" if trusted else ""
        )
        monkeypatch.setenv("FLORA_KNOWN_HOSTS", str(hosts))
        monkeypatch.setenv("FLORA_SSH_KEY", str(key))

        def accept():
            sock.settimeout(15)
            conn, _ = sock.accept()
            with paramiko.Transport(conn) as transport:
                transport.add_server_key(public)
                transport.set_subsystem_handler("sftp", paramiko.SFTPServer, Sandbox)
                transport.start_server(server=Peer(root, client))
                channels = []
                while transport.is_active():
                    ch = transport.accept(0.1)
                    if ch:
                        channels.append(ch)

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        try:
            yield Compute(
                kind="ssh",
                ssh_host="127.0.0.1",
                ssh_port=port,
                ssh_user="fixture",
                ssh_python=sys.executable,
                timeout=120,
                device="cpu",
            )
        finally:
            thread.join(3)
        assert not list(root.iterdir())


@pytest.mark.skipif(sys.platform == "win32", reason="fixture emulates a POSIX SSH server")
def test_ssh_transfer(workspace, tmp_path, monkeypatch):
    with server(tmp_path, monkeypatch, True) as backend:
        run = snapshot(RunConfig(epochs=1, batch_size=128, augment=Augment(size=8), backend=backend))
        dispatch(run)
        assert read_json(run / "state.json")["status"] == "completed"
        assert read_json(run / "latest.json")["event"] == "val"
        assert (run / "ckpts/last.pt").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="fixture emulates a POSIX SSH server")
def test_unknown_host_refused(workspace, tmp_path, monkeypatch):
    with server(tmp_path, monkeypatch, False) as backend:
        run = snapshot(RunConfig(backend=backend))
        with pytest.raises(paramiko.SSHException, match="known_hosts"):
            dispatch(run)
        assert read_json(run / "state.json")["status"] == "failed"
