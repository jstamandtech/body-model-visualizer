import pathlib
import pickle
import sys
import types
import inspect
import numpy as np

# ---- Shim 1: restore NumPy 2.x aliases so chumpy can import ----
_aliases = {
    "int": int,
    "bool": bool,
    "float": float,
    "complex": complex,
    "object": object,
    "unicode": str,
    "str": str,
}
for name, val in _aliases.items():
    if not hasattr(np, name):
        setattr(np, name, val)
# ---------------------------------------------------------------

# ---- Shim 2: Python 3.12 removed inspect.getargspec; chumpy needs it ----
if not hasattr(inspect, "getargspec"):
    from inspect import getfullargspec
    from collections import namedtuple
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")
    def getargspec(func):
        fs = getfullargspec(func)
        return ArgSpec(fs.args, fs.varargs, fs.varkw, fs.defaults)
    inspect.getargspec = getargspec  # type: ignore[attr-defined]
# -------------------------------------------------------------------------

def _to_numpy(obj):
    # Many chumpy arrays expose .r or can be coerced by np.asarray
    for attr in ("r", "A", "x"):  # common chumpy attributes
        if hasattr(obj, attr):
            try:
                return np.asarray(getattr(obj, attr))
            except Exception:
                pass
    try:
        return np.asarray(obj)
    except Exception:
        return obj

def _strip_chumpy(obj):
    if isinstance(obj, dict):
        return {k: _strip_chumpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = type(obj)
        return t(_strip_chumpy(v) for v in obj)

    # Try to detect chumpy types without importing it directly here.
    # When pickle loads, it will import chumpy.* classes; we detect by module name.
    mod = getattr(type(obj), "__module__", "")
    if mod.startswith("chumpy"):
        return _to_numpy(obj)
    return obj

def convert_one(src: pathlib.Path, dst: pathlib.Path):
    with src.open("rb") as f:
        # Some SMPL/SMPL-X pkls were saved with py2; latin1 avoids UnicodeDecodeError
        data = pickle.load(f, encoding="latin1")
    clean = _strip_chumpy(data)
    with dst.open("wb") as f:
        pickle.dump(clean, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Converted: {src.name}  →  {dst.name}")

if __name__ == "__main__":
    # example:
    # python convert_smpl_models.py
    models = [
        ("./data/body_models/smpl/SMPL_NEUTRAL.pkl", "./data/body_models/smpl/SMPL_NEUTRAL.pkl"),
        #("SMPL_MALE.pkl", "SMPL_MALE_ncpy.pkl"),
        #("SMPL_FEMALE.pkl", "SMPL_FEMALE_ncpy.pkl"),
    ]
    for src, dst in models:
        convert_one(pathlib.Path(src), pathlib.Path(dst))
        print("Wrote", dst)
