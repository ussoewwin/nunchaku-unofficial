import ast
import importlib
import pathlib
import unittest

import nunchaku
import nunchaku._compat as compat

MODULES = (
    "caching.diffusers_adapters",
    "caching.diffusers_adapters.flux",
    "caching.diffusers_adapters.flux_v2",
    "caching.diffusers_adapters.sana",
    "caching.teacache",
    "caching.utils_v2",
    "lora.flux.diffusers_converter",
    "models.attention",
    "models.attention_processors.qwenimage",
    "models.attention_processors.zimage",
    "models.embeddings",
    "models.ip_adapter.diffusers_adapters",
    "models.ip_adapter.diffusers_adapters.flux",
    "models.ip_adapter.utils",
    "models.normalization",
    "models.pulid.eva_clip.hf_model",
    "models.pulid.pulid_forward",
    "models.safety_checker",
    "models.text_encoders.t5_encoder",
    "models.transformers.transformer_flux",
    "models.transformers.transformer_flux_v2",
    "models.transformers.transformer_qwenimage",
    "models.transformers.transformer_sana",
    "models.transformers.transformer_zimage",
    "models.transformers.utils",
    "models.unets.unet_sdxl",
    "ops.fused",
    "pipeline.pipeline_flux_pulid",
    "test",
)


class TestCompatImports(unittest.TestCase):
    def test_import_probe_29_modules(self):
        self.assertEqual(len(MODULES), 29)
        for name in MODULES:
            importlib.import_module(f"nunchaku.{name}")

    def test_only_compat_imports_diffusers_and_transformers(self):
        pkg = pathlib.Path(nunchaku.__file__).resolve().parent
        offenders = []
        for path in sorted(pkg.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for mod in modules:
                    if mod.split(".")[0] in ("diffusers", "transformers") and path.name != "_compat.py":
                        offenders.append(f"{path.relative_to(pkg).as_posix()}:{node.lineno}:{mod}")
        self.assertEqual(offenders, [])

    def test_compat_symbols_resolve(self):
        for name in compat._DIFFUSERS_SYMBOLS:
            self.assertTrue(hasattr(compat, name), name)
        for name in compat._TRANSFORMERS_SYMBOLS:
            self.assertTrue(hasattr(compat, name), name)
        self.assertTrue(hasattr(compat, "ZImageFeedForward"))
        self.assertTrue(hasattr(compat.logging, "get_logger"))
        self.assertEqual(compat.__version__, importlib.import_module("diffusers").__version__)
        self.assertTrue(hasattr(compat, "diffusers"))
        self.assertTrue(hasattr(compat, "transformers"))

    def test_resolve_uses_fallback_path(self):
        value = compat._resolve("DiffusionPipeline", "nunchaku_no_such_module_xyz", "diffusers")
        self.assertIs(value, importlib.import_module("diffusers").DiffusionPipeline)

    def test_resolve_raises_for_unknown_symbol(self):
        with self.assertRaises(ImportError):
            compat._resolve("NoSuchSymbolXYZ", "diffusers")


if __name__ == "__main__":
    unittest.main()
