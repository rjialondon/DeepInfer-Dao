"""Borrow an idle Dao session for one row; the generator owns no child process."""
import importlib.util
from pathlib import Path


_directory = Path(__file__).resolve().parent
_path = _directory / "models" / "v4_modules" / "_cross_layer_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_layer_utils_driver.dao"
invoke = _transport.invoke
