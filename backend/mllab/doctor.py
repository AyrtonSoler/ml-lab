"""Checks that every compiled dependency can actually be loaded on this machine.

On Windows, Smart App Control / App Control for Business can block unsigned native modules (.pyd, .dll) from
packages that are too new to have built reputation. That surfaces later as a confusing ImportError inside a job.
`mllab doctor` loads each package (and its submodules) in a separate process, because some runtimes must not
share one (e.g. PyTorch and XGBoost/LightGBM OpenMP on macOS), and reports what was blocked.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

# package -> walk submodules too (cheap for most; torch is large, so only its top level is imported)
PACKAGES = {"numpy": False, "pandas": False, "pyarrow": False, "scipy": True, "sklearn": True, "xgboost": True,
            "lightgbm": True, "numba": True, "pynndescent": True, "umap": True, "torch": False, "torchvision": False,
            "PIL": False, "optuna": True, "sqlalchemy": False, "yaml": False}
# Optional features: if blocked, only that feature turns off (e.g. ONNX export); the lab still works.
FEATURES = {"onnx": "exportar a ONNX", "onnxscript": "exportar a ONNX"}

CHILD = r"""
import importlib, json, pkgutil, sys
pkg, walk = sys.argv[1], sys.argv[2] == "1"
errors = []
try:
    m = importlib.import_module(pkg)
except Exception as e:
    print(json.dumps({"errors": [[pkg, f"{type(e).__name__}: {e}"]]})); sys.exit()
SKIP = (".tests", "._test", ".conftest", ".testing", "__main__")

def walk_pkg(mod):
    # Own walker: pkgutil.walk_packages imports subpackages itself and lets non-ImportError exceptions escape.
    for info in pkgutil.iter_modules(mod.__path__, mod.__name__ + "."):
        if any(t in info.name for t in SKIP):
            continue
        try:
            sub = importlib.import_module(info.name)
        except ImportError as e:
            if "DLL load failed" in str(e):
                errors.append([info.name, str(e)])
            continue
        except BaseException:  # optional extras, pytest skips...: not what we look for
            continue
        if info.ispkg:
            walk_pkg(sub)

if walk and hasattr(m, "__path__"):
    walk_pkg(m)
print(json.dumps({"errors": errors}))
"""

BLOCK_HINTS = ("Control de aplicaciones", "Application Control", "blocked", "bloque")
# Optional native layers that need extra runtimes (Intel TBB, OpenMP): numba falls back to its own workqueue.
OPTIONAL = {"numba.np.ufunc.tbbpool", "numba.np.ufunc.omppool"}


def _check(pkg: str, walk: bool) -> dict:
    try:
        out = subprocess.run([sys.executable, "-c", CHILD, pkg, "1" if walk else "0"],  # noqa: S603
                             capture_output=True, text=True, timeout=600)
        res = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else \
            {"errors": [[pkg, f"exit {out.returncode}: {out.stderr.strip()[-300:]}"]]}
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        res = {"errors": [[pkg, str(e)]]}
    res["errors"] = [e for e in res["errors"] if e[0] not in OPTIONAL]
    return res


def run() -> int:
    bad = 0
    for pkg, walk in {**PACKAGES, **dict.fromkeys(FEATURES, False)}.items():
        res = _check(pkg, walk)
        if res["errors"]:
            # Smart App Control may block the first load of a file it has not seen yet while it looks up its
            # reputation, then allow it: retry once before reporting.
            time.sleep(3)
            res = _check(pkg, walk)
        if not res["errors"]:
            print(f"ok       {pkg}")
            continue
        if pkg in FEATURES:
            print(f"WARN     {pkg}: does not load, so {FEATURES[pkg]} is turned off ({res['errors'][0][1][:120]})")
            continue
        bad += 1
        blocked = any(any(h in msg for h in BLOCK_HINTS) for _, msg in res["errors"])
        print(f"{'BLOCKED' if blocked else 'ERROR  '}  {pkg}: {len(res['errors'])} module(s)")
        for name, msg in res["errors"][:5]:
            print(f"           {name}: {msg[:160]}")
    if bad:
        print("\nSome native modules could not be loaded. On Windows with Smart App Control, pin the affected "
              "package to an older release (see pyproject.toml) instead of turning the protection off.")
    return 1 if bad else 0
