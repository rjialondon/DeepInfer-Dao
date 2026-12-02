"""Load the fixed decoder caller for isolated regressions of earlier components."""
import hashlib
import importlib.util
from pathlib import Path
import sys


MODULE = "deepinfer.model_executor.models.decoder_layer"
PATH = MODULE.replace(".", "/") + ".py"
SHA256 = "ee069c0c21181d1056f3e45f17e333c063f6c36a90273c3816b17769ae11bf7e"


def load(original):
    path = Path(original).resolve() / PATH
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Unexpected decoder caller at {path}")
    spec = importlib.util.spec_from_file_location(MODULE, path)
    module = importlib.util.module_from_spec(spec)
    parent, _, name = MODULE.rpartition(".")
    sys.modules[MODULE] = module
    setattr(sys.modules[parent], name, module)
    spec.loader.exec_module(module)
    return module
