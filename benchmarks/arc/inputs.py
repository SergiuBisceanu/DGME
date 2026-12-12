"""Obtain immutable public model/data snapshots for the ARC replication."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "allenai/ai2_arc"
DATA_REV = "210d026faf9955653af8916fad021475a3f00453"
MODELS = {"donor": "EleutherAI/pythia-70m", "recipient": "Qwen/Qwen3-0.6B-Base"}


def convert(snapshot, output, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        table = pq.read_table(
            snapshot / "ARC-Challenge" / f"{split}-00000-of-00001.parquet"
        )
        rows = json.dumps(
            table.to_pylist(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        if hashlib.sha256(rows).hexdigest() != schema["arc_sha"][split]:
            raise ValueError(
                "Public ARC split differs from registered content: " + split
            )
        path = output / f"ai2_arc-{split}.arrow"
        with (
            pa.OSFile(str(path), "wb") as sink,
            pa.ipc.new_stream(sink, table.schema) as writer,
        ):
            writer.write_table(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-snapshot",
        type=Path,
        help="Convert an existing dataset snapshot only, without network",
    )
    args = parser.parse_args()
    pins = json.loads((HERE / "inputs.json").read_text())
    root = args.output
    if args.data_snapshot:
        convert(args.data_snapshot, root / "arc", pins)
        return
    from huggingface_hub import snapshot_download

    files = [f"ARC-Challenge/{s}-00000-of-00001.parquet" for s in ("train", "test")]
    snapshot = Path(
        snapshot_download(
            DATA, repo_type="dataset", revision=DATA_REV, allow_patterns=files
        )
    )
    convert(snapshot, root / "arc", pins)
    for name, repo in MODELS.items():
        dest = root / name
        snapshot_download(
            repo,
            revision=pins["model_revisions"][name],
            local_dir=dest,
            allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"],
        )
        for filename, digest in pins["model_files"][name].items():
            with (dest / filename).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(
                        "Model file differs from registration: " + filename
                    )


if __name__ == "__main__":
    main()
