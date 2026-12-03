"""Keep configuration objects and lazy Python imports on the calling thread."""
import importlib.util
import operator
from pathlib import Path


_directory = Path(__file__).resolve().parent
_path = _directory / "model_executor" / "layers" / "_sampler_utils_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_model_config_loader_driver.dao"
_host._COMPARE["LtE"] = operator.le

# Preserve IMPORT_FROM semantics, including the lazy package getter and import
# hooks. The module's single import is fixed by the source profile at build time.
_import_hf = compile("from deepinfer.hugging_face import load_hf_model_config",
                     "<model_config_loader Dao import>", "exec")


class _Frame(_host._Frame):
    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            if row[0] not in ("import_from", "raise"):
                continue
            if start < i:
                super().block(instructions[start:i])
            if row[0] == "raise":
                raise self.reg[row[1]]
            if row[1:] != ["deepinfer.hugging_face", [["load_hf_model_config", "load_hf_model_config"]]]:
                raise RuntimeError("unexpected import in model configuration Dao")
            exec(_import_hf, self.namespace, self.reg)
            start = i + 1
        return super().block(instructions[start:])


_host._Frame = _Frame
invoke = _transport.invoke
