"""Smoke-test imports, static app and SQLite schema in an isolated scratch directory."""

import tempfile
from pathlib import Path

from ..app import app
from ..db.metadata import Registry
from .runtime import installed_version
from .trust import WORKSPACE_SCHEMA


def main():
    assert app.version == installed_version()
    assert any(getattr(route, "name", None) == "frontend" for route in app.routes)
    with tempfile.TemporaryDirectory() as scratch:
        db = Registry(Path(scratch) / "probe.sqlite")
        try:
            with db.engine.begin() as c:
                assert c.exec_driver_sql("PRAGMA user_version").scalar_one() == WORKSPACE_SCHEMA
                assert c.exec_driver_sql("PRAGMA integrity_check").scalar_one() == "ok"
        finally:
            db.close()


if __name__ == "__main__":
    main()
