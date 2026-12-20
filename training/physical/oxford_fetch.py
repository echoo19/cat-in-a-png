"""Fetch pinned Oxford-IIIT Pet parquet files, check the archive bytes."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/089695c834a7deb60505b7cc506672db1c31a6aa/data/"
FILES = {
    "train": (
        377611203,
        "b9ff432b33c77f4b50014684f25686a1cd523090686571743a6b7a257af27422",
    ),
    "test": (
        412654113,
        "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754",
    ),
}


def fetch(split):
    size, sha = FILES[split]
    path = Path(f"data/ox_{split}.parquet")
    if (
        path.exists()
        and path.stat().st_size == size
        and hashlib.sha256(path.read_bytes()).hexdigest() == sha
    ):
        return path
    url = BASE + split + "-00000-of-00001.parquet"
    chunk = 4000000

    def part(start):
        stop = min(size, start + chunk)
        f = path.with_suffix(f".{start}.part")
        if not f.exists() or f.stat().st_size != stop - start:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--max-time",
                    "90",
                    "--range",
                    f"{start}-{stop - 1}",
                    url,
                    "-o",
                    str(f),
                ],
                check=True,
            )
        assert f.stat().st_size == stop - start
        return f

    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(part, range(0, size, chunk)))
    with path.open("wb") as out:
        for f in files:
            out.write(f.read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    for f in files:
        f.unlink()
    print(path, sha, flush=True)
    return path


if __name__ == "__main__":
    for key in FILES:
        fetch(key)
