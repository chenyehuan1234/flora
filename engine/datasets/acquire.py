from pathlib import Path

from .local import index
from .registry import ensure_digits


def acquire(source, progress=lambda *_: None):
    if source.provider == "builtin":
        return ensure_digits()
    if source.provider == "local":
        return index(Path(source.location), source, progress)
    from .hub import materialize

    path = materialize(source, progress)
    return index(path, source, lambda v, label: progress(0.76 + 0.24 * v, label))
