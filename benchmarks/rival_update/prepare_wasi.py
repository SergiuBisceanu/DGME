"""Install the pinned CPython WASI image locally, without running it."""

import argparse
import hashlib
import io
from pathlib import Path
import tempfile
import zipfile

from guest import PIN


def prepare(destination):
    archive = destination.parent / "grader-python-3.13.15.zip"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new runtime directory: {destination}")
    if archive.is_symlink() or not archive.is_file():
        raise ValueError(f"Expected a local archive: {archive}")
    # Verify the same bytes we unpack. Reject unexpected files before parsing ZIP headers.
    with archive.open("rb") as source:
        payload = source.read(16 * 1024 * 1024 + 1)
    if hashlib.sha256(payload).hexdigest() != PIN:
        raise ValueError("The CPython WASI archive does not match the registered SHA-256")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir(mode=0o700)
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for entry in z.infolist():
                name = Path(entry.filename)
                if name.is_absolute() or ".." in name.parts or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Invalid runtime archive path")
                z.extract(entry, stage)
        stage.rename(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path, help="New folder beside grader-python-3.13.15.zip")
    args = cli.parse_args()
    prepare(args.destination)
    print(f"Verified the CPython archive and unpacked it into {args.destination}.")
