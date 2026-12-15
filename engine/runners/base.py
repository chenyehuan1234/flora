from abc import ABC, abstractmethod
from pathlib import Path
from subprocess import Popen


class BaseRunner(ABC):
    """Return a handle to the isolated training worker or remote monitor."""

    @abstractmethod
    def start(self, run: Path, resume: bool = False) -> Popen: ...

    def pause(self, run: Path):
        (run / "pause.request").touch()

    @abstractmethod
    def kill(self, run: Path, process: Popen): ...
