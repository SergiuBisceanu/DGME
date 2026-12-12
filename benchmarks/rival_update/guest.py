"""Run each Python answer in a fresh, memory- and fuel-limited read-only WASI guest."""

import builtins
from functools import lru_cache
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import textwrap

RUNTIME = None  # Set by the caller to the verified read-only runtime directory.
PIN = "67e1c32a85d5e0600c0939f5fd4023ca0127f1a9e81f5499697467bda67af78d"
MEMORY = 192 * (1 << 20)
OUTPUT = 2 * (1 << 20)
FUEL = 5_000_000_000


def pack(x):
    kind = type(x).__name__
    if kind in ("NoneType", "bool", "int", "str"):
        return [kind, x]
    if kind == "float":
        return [kind, repr(x)]
    if kind == "complex":
        return [kind, [repr(x.real), repr(x.imag)]]
    if kind == "bytes":
        return [kind, x.hex()]
    if kind in ("list", "tuple", "set", "frozenset"):
        return [kind, [pack(item) for item in x]]
    if kind == "dict":
        return [kind, [[pack(k), pack(v)] for k, v in x.items()]]
    raise TypeError(kind)


def unpack(v):
    k, x = v
    if k == "NoneType" and x is None:
        return None
    if k in ("bool", "int", "str") and type(x).__name__ == k:
        return x
    if k == "float":
        return float(x)
    if k == "complex":
        return complex(*map(float, x))
    if k == "bytes":
        return bytes.fromhex(x)
    if k in ("list", "tuple", "set", "frozenset"):
        return getattr(builtins, k)(unpack(i) for i in x)
    if k == "dict":
        return {unpack(a): unpack(b) for a, b in x}
    raise ValueError("unsupported result type")


def strict_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    return a == b


def extract(answer):
    if type(answer) is not str or len(answer) > 65536:
        return ""
    s = answer.strip("\r\n ")
    if not s.startswith("```"):
        return s
    m = re.fullmatch(
        r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*", s, re.DOTALL | re.IGNORECASE
    )
    return m.group(1) if m else ""


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def machine():
    import wasmtime as w
    import zipfile

    if importlib.metadata.version("wasmtime") != "51.0.0":
        raise RuntimeError("Unexpected Wasmtime version")
    path = RUNTIME.parent / "grader-python-3.13.15.zip"
    if file_sha(path) != PIN:
        raise RuntimeError("Changed CPython image")
    with zipfile.ZipFile(path) as z:
        expected = {n for n in z.namelist() if not n.endswith("/")}
        present = {str(p.relative_to(RUNTIME)) for p in RUNTIME.rglob("*") if p.is_file()}
        if expected != present or any(p.is_symlink() for p in RUNTIME.rglob("*")):
            raise RuntimeError("Unexpected runtime files")
        for n in expected:
            if hashlib.sha256(z.read(n)).hexdigest() != file_sha(RUNTIME / n):
                raise RuntimeError("Changed runtime member: " + n)
    cfg = w.Config()
    cfg.consume_fuel = True
    engine = w.Engine(cfg)
    module = w.Module.from_file(engine, str(RUNTIME / "python.wasm"))
    linker = w.Linker(engine)
    linker.define_wasi()
    return engine, module, linker


def run_guest(script, payload, fuel=FUEL):
    import wasmtime as w

    engine, module, linker = machine()
    store = w.Store(engine)
    store.set_fuel(fuel)
    store.set_limits(memory_size=MEMORY, instances=1, memories=1, table_elements=100000)
    wasi = w.WasiConfig()
    wasi.preopen_dir(str(RUNTIME / "lib"), "/lib", False)
    wasi.env = [("PYTHONHOME", "/"), ("PYTHONHASHSEED", "0"), ("PYTHONUTF8", "1")]
    wasi.argv = [
        "python",
        "-P",
        "-s",
        "-S",
        "-B",
        "-c",
        script,
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True),
    ]
    output = bytearray()
    errors = bytearray()

    def sink(dest):
        def write(buf):
            if len(dest) + len(buf) > OUTPUT:
                return -1
            dest.extend(buf)
            return len(buf)

        return write

    wasi.stdout_custom = sink(output)
    wasi.stderr_custom = sink(errors)
    store.set_wasi(wasi)
    instance = linker.instantiate(store, module)
    try:
        instance.exports(store)["_start"](store)
    except w.ExitTrap as exc:
        if exc.code != 0:
            raise ValueError(
                "guest exit " + str(exc.code) + ": " + errors[:300].decode(errors="replace")
            ) from None
    except w.Trap as exc:
        raise ValueError(
            "guest resource limit or trap: " + str(exc).splitlines()[-1][:160]
        ) from None
    finally:
        store.close()
    return bytes(output).decode("utf-8")


@lru_cache(maxsize=1)
def driver():
    import inspect

    return (
        "import builtins,json,sys\n"
        + inspect.getsource(pack)
        + inspect.getsource(unpack)
        + textwrap.dedent("""
        import contextlib,io
        p=json.loads(sys.argv[1]); namespace={'__name__':'__candidate__'}; results=[]
        class Discard:
            def write(self,s): return len(s)
            def flush(self): pass
        with contextlib.redirect_stdout(Discard()),contextlib.redirect_stderr(Discard()):
            exec(compile(p['source'],'<answer>','exec'),namespace)
            function=namespace[p['entry']]
            for args,kwargs in p['calls']:
                try: results.append(['ok',pack(function(*unpack(args),**unpack(kwargs)))])
                except BaseException as e: results.append(['error',type(e).__name__])
        print(json.dumps(results,ensure_ascii=True,separators=(',',':'),allow_nan=False))
    """)
    )


def invoke(source, entry, calls):
    payload = {
        "source": extract(source),
        "entry": entry,
        "calls": [[pack(args), pack(kwargs)] for args, kwargs in calls],
    }
    text = run_guest(driver(), payload)
    data = json.loads(text)
    if type(data) is not list or len(data) != len(calls):
        raise ValueError("Incomplete guest outputs")
    return [(kind == "ok", unpack(value) if kind == "ok" else None) for kind, value in data]


def fixtures(source, entry, cases):
    if not cases:
        raise ValueError("Grading requires at least one test case")
    try:
        actual = invoke(source, entry, [(r["args"], r.get("kwargs", {})) for r in cases])
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return [False] * len(cases)
    return [ok and strict_equal(value, r["expected"]) for (ok, value), r in zip(actual, cases)]
