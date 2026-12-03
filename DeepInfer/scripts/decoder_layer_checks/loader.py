"""Load the chosen decoder and its DeepSeek and DFlash callers from their actual package trees."""
from contextlib import contextmanager
from pathlib import Path
import sys

from deepseek_checks import loader as deepseek_loader

REL = deepseek_loader.REL
PACKAGE = deepseek_loader.PACKAGE
PRODUCT = ("decoder_layer.py", "decoder_layer.dao", "_decoder_layer_driver.dao", "_decoder_layer_runtime.py")
SHARED = (REL / "_deepseek_runtime.py", *deepseek_loader.SHARED)
SUPPORT = (str(REL / "decoder_layer.py"),)


@contextmanager
def loaded(project, original, *, decoder_project=None, model_project=None, execution_project=None,
           sampling_project=None, dflash_project=None, target_project=None, yoco_project=None, hc_project=None, native=None):
    project = Path(project).resolve()
    original = Path(original).resolve()
    decoder = Path(decoder_project or project).resolve()
    with deepseek_loader.loaded(project, original, decoder_project=decoder, model_project=model_project,
                                execution_project=execution_project, sampling_project=sampling_project,
                                dflash_project=dflash_project, target_project=target_project, yoco_project=yoco_project, hc_project=hc_project, native=native) as deep:
        draft = deep._dflash
        api = draft._decoder
        assert api is sys.modules[PACKAGE + ".decoder_layer"]
        assert deep.DeepseekDecoderLayer is api.DeepseekDecoderLayer
        assert draft.DFlashDecoderLayer is api.DFlashDecoderLayer
        assert api.HCLayerMixin is sys.modules[PACKAGE + ".v4_modules.hc"].HCLayerMixin
        if Path(api.__file__).resolve() != decoder / REL / "decoder_layer.py":
            raise AssertionError(f"Unexpected decoder path {api.__file__}")
        if hasattr(api, "_dao_invoke"):
            runtime = sys.modules[PACKAGE + "._decoder_layer_runtime"]
            model = runtime._transport
            runner = model._transport
            worker = runner._transport
            dflash = worker._transport
            actual = (runtime.__file__, runtime._host._DRIVER, model.__file__, runner.__file__,
                      worker.__file__, dflash.__file__, runtime._host.__file__)
            expected = (REL / "_decoder_layer_runtime.py", REL / "_decoder_layer_driver.dao", *SHARED)
            if tuple(Path(p).resolve() for p in actual) != tuple(decoder / rel for rel in expected):
                raise AssertionError(f"Unexpected decoder transport paths: {actual}")
        api._deepseek, api._dflash = deep, draft
        api._project_root, api._sealed_root = project, original
        api._decoder_root, api._impl_dir = decoder, decoder / REL
        yield api
