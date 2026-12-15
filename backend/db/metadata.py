"""Versioned SQLite metadata. Binary assets never occupy a database row."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import JSON, Column, MetaData, Table, Text, create_engine, delete, select
from sqlalchemy.dialects.sqlite import insert

from ..updates.trust import WORKSPACE_SCHEMA


class Registry:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            "sqlite:///" + path.as_posix(), connect_args={"check_same_thread": False, "timeout": 15}
        )
        metadata = MetaData()
        self.rows = Table(
            "objects",
            metadata,
            Column("space", Text, primary_key=True),
            Column("key", Text, primary_key=True),
            Column("payload", JSON, nullable=False),
        )
        with self.engine.begin() as c:
            c.exec_driver_sql("PRAGMA journal_mode=WAL")
            version = c.exec_driver_sql("PRAGMA user_version").scalar_one()
            if version > WORKSPACE_SCHEMA:
                raise RuntimeError("Workspace requires a newer Flora release")
            metadata.create_all(c)
            if version == 0:
                c.exec_driver_sql(f"PRAGMA user_version={WORKSPACE_SCHEMA}")

    def put(self, space, key, payload):
        q = insert(self.rows).values(space=space, key=key, payload=payload)
        with self.engine.begin() as c:
            c.execute(
                q.on_conflict_do_update(
                    index_elements=["space", "key"], set_={"payload": q.excluded.payload}
                )
            )

    def get(self, space, key, default=None):
        col = self.rows.c
        with self.engine.connect() as c:
            v = c.execute(
                select(col.payload).where(col.space == space, col.key == key)
            ).scalar_one_or_none()
            return default if v is None else v

    def all(self, space):
        col = self.rows.c
        with self.engine.connect() as c:
            return dict(
                c.execute(select(col.key, col.payload).where(col.space == space).order_by(col.key)).all()
            )

    def remove(self, space, key):
        col = self.rows.c
        with self.engine.begin() as c:
            c.execute(delete(self.rows).where(col.space == space, col.key == key))

    def close(self):
        self.engine.dispose()
