"""Convert the original Stanford archive without extracting it or joining its official splits."""

import argparse
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

REVIEW = re.compile(r"aclImdb/(train|test)/(pos|neg)/(\d+)_\d+\.txt")
LIMIT = 256_000


def prepare(archive, output):
    counts = Counter()
    seen = set()
    with output.open("x", encoding="utf-8") as target:
        try:
            with tarfile.open(archive, "r|gz") as source:
                for member in source:
                    m = REVIEW.fullmatch(member.name)
                    if not m:
                        continue
                    if not member.isfile() or not 0 < member.size <= LIMIT or member.name in seen:
                        raise ValueError("Invalid or duplicate IMDb review " + member.name)
                    seen.add(member.name)
                    split, label, _ = m.groups()
                    data = source.extractfile(member)
                    if data is None:
                        raise ValueError("Could not read " + member.name)
                    text = data.read(LIMIT + 1).decode("utf-8")
                    target.write(
                        json.dumps(
                            dict(text=text, label=label, official_split=split, review_id=member.name),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    counts[split, label] += 1
            if counts != {
                (split, label): 12500 for split in ("train", "test") for label in ("pos", "neg")
            }:
                raise ValueError(f"Expected official 25,000/25,000 labels; got {dict(counts)}")
        except BaseException:
            target.close()
            output.unlink()
            raise
    print("Wrote 25,000 train and 25,000 test rows; test membership preserved:", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    prepare(a.archive, a.output)
