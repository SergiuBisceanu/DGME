"""Time DGME matrix products with NumPy BLAS and the optional tinygrad CPU backend."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

# (output rows, shared contraction dimension, output columns). The first donor
# draw in the 35B experiment contributed 2,205 positions from 64 programs.
SHAPES = {
    "initial_gradient": (2048, 2205, 512),
    "reader_rank8": (2205, 512, 8),
    "reader_rank16": (2205, 512, 16),
    "merge_rank16": (2048, 16, 512),
}


def measure(repetitions, functions):
    """Warm each implementation, rotate ordering, and time with inputs already resident."""
    samples = {name: [] for name in functions}
    for fn in functions.values():
        for i in range(3):
            fn(i % 2)
    order = list(functions)
    for rep in range(repetitions):
        for name in order[rep % len(order) :] + order[: rep % len(order)]:
            start = time.perf_counter_ns()
            functions[name](rep % 2)
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
    return {
        key: {"median_ms": median(values), "samples_ms": values}
        for key, values in samples.items()
    }


def products(np, rng, shape, repetitions, with_tinygrad):
    rows, inner, cols = shape
    inputs = [rng.normal(size=(rows, inner)) for _ in range(2)]
    right = rng.normal(size=(inner, cols))
    oracle = [a @ right for a in inputs]
    functions = {"numpy_blas": lambda i: inputs[i] @ right}
    errors = {}
    if with_tinygrad:
        from tinygrad import Device, Tensor, TinyJit

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from method.products import fused_contraction

        device = Device["CPU"]
        left = [Tensor(a, device="CPU").realize() for a in inputs]
        b = Tensor(right, device="CPU").realize()

        @TinyJit
        def product(a, b):
            # The compiler can fuse this broadcast and reduction without building
            # an M x N x K temporary. Keep the contraction in FP64 like the solver.
            return fused_contraction(a, b).realize()

        def run(i):
            out = product(left[i], b)
            device.synchronize()
            return out

        functions["tinygrad_fused_cpu"] = run
        # Exercise the interpreter path, JIT capture and replay on distinct inputs.
        for i in [0, 1, 0, 1]:
            actual = run(i).numpy()
            if actual.dtype != np.float64:
                raise ArithmeticError("The kernel changed the solver's FP64 precision")
            expected = oracle[i]
            np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)
            errors[str(i)] = {
                "max_abs": float(np.max(np.abs(actual - expected))),
                "relative_frobenius": float(
                    np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                ),
            }
    results = measure(repetitions, functions)
    return {
        "shape_mkn": list(shape),
        "dtype": "float64",
        "max_error_by_input": errors,
        "timings": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tinygrad",
        action="store_true",
        help="also run Hotz's fused broadcast/reduction on CPU",
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 3 or args.threads < 1:
        parser.error("use at least three repeats and a positive thread count")
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUM_CPU_THREADS",
    ):
        os.environ[name] = str(args.threads)
    import numpy as np

    rng = np.random.default_rng(20261210)
    build = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    model = platform.machine()
    if platform.system() == "Darwin":
        data = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        if data.returncode == 0:
            model = data.stdout.strip()
    result = {
        "scope": "Warm CPU products on resident, contiguous FP64 inputs; setup, JIT compilation and readback excluded.",
        "machine": model,
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": build.get("name"),
        "tinygrad": version("tinygrad") if args.tinygrad else None,
        "threads_requested": args.threads,
        "repeats": args.repeats,
        "seed": 20261210,
        "products": {},
    }
    for name, shape in SHAPES.items():
        result["products"][name] = products(np, rng, shape, args.repeats, args.tinygrad)
        times = result["products"][name]["timings"]
        print(
            name,
            " ".join(f"{key}={v['median_ms']:.4f} ms" for key, v in times.items()),
            flush=True,
        )
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
