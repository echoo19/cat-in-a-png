"""Fetch the CIFAR-10 binary release with fixed checksum and filenames."""

import hashlib
import tarfile
import urllib.request
from pathlib import Path


def main():
    data = Path("data")
    archive = data / "cifar.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(
            "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", archive
        )
    with archive.open("rb") as handle:
        assert (
            hashlib.file_digest(handle, "sha256").hexdigest()
            == "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
        )
    directory = Path("cifar-10-batches-bin")
    (data / directory).mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for name in ["test_batch"] + [f"data_batch_{i}" for i in range(1, 6)]:
            relative = directory / (name + ".bin")
            raw = tar.extractfile(str(relative)).read()
            assert len(raw) == 30730000
            (data / relative).write_bytes(raw)


if __name__ == "__main__":
    main()
