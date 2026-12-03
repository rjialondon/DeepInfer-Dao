"""Run mHC control flow with its own pool of Dao sessions on each host thread."""
import importlib.util
import operator
from pathlib import Path


_path = Path(__file__).resolve().with_name("_attn_runtime.py")
_spec = importlib.util.spec_from_file_location(__name__ + "._host", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _path.with_name("_hc_driver.dao")
_host._COMPARE["GtE"] = operator.ge
invoke = _host.invoke
_close_sessions = _host._close_sessions
