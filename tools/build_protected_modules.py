from __future__ import annotations

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parents[1]
ROOT_MODULES = [
    "asr_engine",
    "asr_postprocess",
    "asr_punctuate",
    "english_asr_normalizer",
    "phonetic_ime_bridge",
]
SCRIPT_MODULES = [
    ("audio_phonetic_rime_probe", ROOT / "runtime" / "phonetic_ime" / "scripts" / "audio_phonetic_rime_probe.py"),
    ("english_hallelujah_decode", ROOT / "runtime" / "phonetic_ime" / "scripts" / "english_hallelujah_decode.py"),
    ("export_phonetic_layer", ROOT / "runtime" / "phonetic_ime" / "scripts" / "export_phonetic_layer.py"),
    ("pause_boundary_segmenter", ROOT / "runtime" / "phonetic_ime" / "scripts" / "pause_boundary_segmenter.py"),
    ("text_to_phonetic_units", ROOT / "runtime" / "phonetic_ime" / "scripts" / "text_to_phonetic_units.py"),
]


extensions = [
    Extension(name, [str(ROOT / f"{name}.py")])
    for name in ROOT_MODULES
]
extensions.extend(Extension(name, [str(path)]) for name, path in SCRIPT_MODULES)

setup(
    name="wangcai_protected_modules",
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "embedsignature": False,
            "binding": False,
        },
    ),
    script_args=["build_ext", "--inplace"],
)
