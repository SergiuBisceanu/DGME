"""Published inputs and source digests for the rank-16 LoReFT comparison."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "rival_update"
SHARED_PINS = {
    "training.json": "bf3ed77e251ea7b361b3b43b96f579e0de898ec153c5e286abf70a9634b28989",
    "external-inputs.json": "37fd02214b76b01c75b3b0dfa08bfa45f1705a1003d1b9ea6cb08176e96b3d06",
}
# Keep the local replay module ahead of the other benchmark's replay.py.
sys.path.insert(1, str(SHARED))
from inputs import require, sha

ARMS = ("dgme16", "loreft16")
PINS = {
    "validation.json": "bba9a1c5b34560fc26e7262112c38d36357930fade7a68be767dc68d692ca379",
    "protocol.json": "fe13dd0670e0c4bd465b2d44c9d6fa564e9afa37798a1a0f3a53c65154bd2730",
    "outcomes.json": "9f6f79ca82b436606374b828ce642853c0d859d056a0ca79f6155f2288fcca8c",
    "traces.json": "bad8eb959e1a00e9cfb2387a361e5adda5a24723ff23e12ea79109ccc9fb121c",
}


def registered(name):
    raw = (HERE / name).read_bytes()
    require(sha(raw) == PINS[name], f"Registered {name} has changed")
    return json.loads(raw)


def shared_metadata(name):
    raw = (SHARED / name).read_bytes()
    require(sha(raw) == SHARED_PINS[name], f"Original benchmark inputs changed: {name}")
    return json.loads(raw)
