"""Drive the sampler coordinator using the sampling helpers' per-frame deadline and cleanup."""
import importlib.util
from pathlib import Path


_path = Path(__file__).resolve().with_name("_sampler_utils_runtime.py")
# Give coordination its own driver and thread-local sessions. Nested target and
# draft calls can use the helpers without replacing an active coordinator frame.
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_transport._host._DRIVER = _path.with_name("_sampler_driver.dao")
invoke = _transport.invoke
