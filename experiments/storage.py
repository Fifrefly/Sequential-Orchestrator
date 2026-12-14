"""Atomic JSON, CSV, and columnar array storage."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def atomic(path, mode, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs) as file:
        temporary = Path(file.name)
    try:
        with temporary.open(mode, **kwargs) as file:
            writer(file)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, "w", lambda file: json.dump(value, file, allow_nan=False, separators=(",", ":")))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_arrays(path, **arrays):
    atomic(path, "wb", lambda file: np.savez_compressed(file, **arrays))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    def write(file):
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    atomic(path, "w", write)
