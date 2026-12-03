"""Load fixed model dependencies for isolated regressions of earlier components."""
import hashlib
import importlib.util
from pathlib import Path
import sys


MODULE = "deepinfer.model_executor.models.decoder_layer"
PATH = MODULE.replace(".", "/") + ".py"
SHA256 = "ee069c0c21181d1056f3e45f17e333c063f6c36a90273c3816b17769ae11bf7e"


HC_MODULE = "deepinfer.model_executor.models.v4_modules.hc"
HC_PATH = HC_MODULE.replace(".", "/") + ".py"
HC_SHA256 = "dd12f8abe5e45484fd3cfed1d22795dc93bc28944e39c22f9e74ea89e60b0687"


CROSS_MODULE = "deepinfer.model_executor.models.v4_modules.cross_layer"
CROSS_PATH = CROSS_MODULE.replace(".", "/") + ".py"
CROSS_SHA256 = "250c1815a4ccb286d040c5c2773f337d7fee03b645f13004c7cdf70704ee9536"


def load(original, *, module_name=MODULE):
    relative, signature = {
        MODULE: (PATH, SHA256),
        HC_MODULE: (HC_PATH, HC_SHA256),
        CROSS_MODULE: (CROSS_PATH, CROSS_SHA256),
    }[module_name]
    path = Path(original).resolve() / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != signature:
        raise ValueError(f"Unexpected reference module at {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    parent, _, name = module_name.rpartition(".")
    sys.modules[module_name] = module
    setattr(sys.modules[parent], name, module)
    spec.loader.exec_module(module)
    return module
