"""Lock user-supplied split membership, with a deterministic train-only holdout."""

import hashlib
from collections import defaultdict

ALIASES = {"train": "train", "validation": "val", "val": "val", "test": "test"}


class FixedSplit:
    def __init__(self, source):
        self.source = source
        self.parts = {"train": [], "val": [], "test": []}
        self.ids = []
        self.seen = set()

    def add(self, row, line):
        src = self.source
        value = row.get(src.split_column) if isinstance(row, dict) else None
        phase = ALIASES.get(value.strip().lower()) if isinstance(value, str) else None
        if phase is None:
            raise ValueError(f"Invalid split at record {line}: use train, val (or validation), or test")
        raw = row.get(src.split_id_column) if src.split_id_column else line
        if isinstance(raw, bool) or not isinstance(raw, (str, int)) or not str(raw).strip():
            raise ValueError(f"Missing or invalid row ID at record {line}")
        key = str(raw).strip()
        if key in self.seen:
            raise ValueError(f"Duplicate row ID at record {line}; each record must belong to one split")
        self.seen.add(key)
        self.parts[phase].append(len(self.ids))
        self.ids.append(key)

    def finish(self, labels):
        p = self.parts
        assert len(labels) == len(self.ids)
        if not p["train"] or not p["test"]:
            raise ValueError("Fixed splits require a nonempty train and test set")
        fraction = self.source.holdout_validation
        if fraction is not None:
            if p["val"]:
                raise ValueError("Validation rows already exist; switch off validation holdout")
            n = len(p["train"])
            k = int(n * fraction + 0.5)
            if not 0 < k < n:
                raise ValueError("Validation fraction must leave nonempty training and validation sets")
            groups = defaultdict(list)
            for i in p["train"]:
                groups[labels[i] if self.source.stratified else ""].append(i)
            if self.source.stratified and any(len(group) < 2 for group in groups.values()):
                raise ValueError("Train-only holdout needs at least two rows per class when stratifying")
            caps = {label: len(rows) - 1 for label, rows in groups.items()}
            if k > sum(caps.values()):
                raise ValueError("Validation fraction is too large to retain every training class")
            targets = {label: len(rows) * k / n for label, rows in groups.items()}
            counts = {label: min(caps[label], int(targets[label])) for label in groups}
            while sum(counts.values()) < k:
                best = max(
                    (label for label in sorted(groups) if counts[label] < caps[label]),
                    key=lambda label: targets[label] - counts[label],
                )
                counts[best] += 1

            def rank(i):
                return hashlib.sha256(f"{self.source.seed}:{self.ids[i]}".encode()).digest()

            val = {i for label, rows in groups.items() for i in sorted(rows, key=rank)[: counts[label]]}
            p["val"] = sorted(val)
            p["train"] = [i for i in p["train"] if i not in val]
        if not p["val"]:
            raise ValueError(
                "Provide validation rows or explicitly choose a train-only validation holdout"
            )
        if set(labels) - {labels[i] for i in p["train"]}:
            raise ValueError("Every class needs at least one training example")
        return p
