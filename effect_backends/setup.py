import glob
import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    import pybind11
except ImportError as exc:  # pragma: no cover - setup-time diagnostic.
    raise SystemExit("pybind11 is required to build effect_backends") from exc


class BuildExt(build_ext):
    def build_extensions(self):
        self.compiler.src_extensions.append(".mm")
        super().build_extensions()


def _openmp_paths():
    prefix = os.environ.get("CONDA_PREFIX", "")
    include_dir = os.path.join(prefix, "include") if prefix else ""
    library_dir = os.path.join(prefix, "lib") if prefix else ""
    if (
        include_dir
        and library_dir
        and os.path.exists(os.path.join(include_dir, "omp.h"))
        and os.path.exists(os.path.join(library_dir, "libomp.dylib"))
    ):
        return [include_dir], [library_dir]
    return [], []


_openmp_include_dirs, _openmp_library_dirs = _openmp_paths()
_openmp_compile_args = ["-O3", "-Xpreprocessor", "-fopenmp"] if _openmp_include_dirs else ["-O3"]
_openmp_link_args = ["-lomp"] if _openmp_include_dirs else []


def _bokeh_refine_extensions():
    """玉ボケ補正の C++ 版。OpenCV の静的ライブラリ (scripts/build_opencv_static.sh) が無ければ作らない (Python 版で動く)。"""
    opencv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".pixi", "opencv-install")
    libs = [os.path.join(opencv, "lib", f"libopencv_{name}.a") for name in ("imgproc", "geometry", "flann", "core")]
    libs = [path for path in libs if os.path.exists(path)]
    if not libs:
        print("effect_backends: skip _bokeh_refine_cpu (run scripts/build_opencv_static.sh first)")
        return []
    third_party = sorted(glob.glob(os.path.join(opencv, "lib", "opencv*", "3rdparty", "*.a")))
    return [
        Extension(
            "effect_backends._bokeh_refine_cpu",
            ["bokeh_refine_module.cpp", *(f"bokeh_refine_{part}.cpp" for part in ("flat", "gates", "ring", "protect", "detect"))],
            include_dirs=[os.path.join(opencv, "include", "opencv5")],
            language="c++",
            # Python 版とビット一致させるため、積和を融合せず、sin と cos もまとめない
            extra_compile_args=["-std=c++17", "-O2", "-ffp-contract=off", "-fno-builtin"],
            extra_link_args=[*libs, *third_party, "-framework", "Accelerate", "-Wl,-dead_strip"],
        )
    ]


setup(
    name="platypus-effect-backends",
    version="0.1.0",
    packages=["effect_backends"],
    package_dir={"effect_backends": "."},
    cmdclass={"build_ext": BuildExt},
    ext_modules=[
        Extension(
            "effect_backends._vignette_cpu",
            ["vignette_pybind.cpp", "vignette_cpu.c"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3"],
        ),
        Extension(
            "effect_backends._cross_filter_cpu",
            ["cross_filter_pybind.cpp", "cross_filter_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._colour_functions_cpu",
            ["colour_functions_pybind.cpp", "colour_functions_cpu.c"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3"],
        ),
        Extension(
            "effect_backends._film_process_cpu",
            ["film_process_pybind.cpp", "film_process_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._color_separation_cpu",
            ["color_separation_pybind.cpp", "color_separation_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._film_grain_cpu",
            ["film_grain_pybind.cpp", "film_grain_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._subpixel_shift_cpu",
            ["subpixel_shift_pybind.cpp", "subpixel_shift_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._low_frequency_transfer_cpu",
            ["low_frequency_transfer_pybind.cpp", "low_frequency_transfer_cpu.c"],
            include_dirs=[pybind11.get_include(), *_openmp_include_dirs],
            library_dirs=_openmp_library_dirs,
            language="c++",
            extra_compile_args=_openmp_compile_args,
            extra_link_args=_openmp_link_args,
        ),
        Extension(
            "effect_backends._low_frequency_transfer_metal",
            ["low_frequency_transfer_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._cross_filter_metal",
            ["cross_filter_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._image_transform_metal",
            ["image_transform_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._film_grain_metal",
            ["film_grain_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._color_separation_metal",
            ["color_separation_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lut_metal",
            ["lut_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._local_contrast_metal",
            ["local_contrast_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lens_character_metal",
            ["lens_character_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._capture_sharpening_metal",
            ["capture_sharpening_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._painterly_metal",
            ["painterly_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._watercolor_metal",
            ["watercolor_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._dehaze_metal",
            ["dehaze_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lens_aberration_metal",
            ["lens_aberration_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._coating_metal",
            ["coating_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lens_effect_metal",
            ["lens_effect_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lens_blur_metal",
            ["lens_blur_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._lens_correction_metal",
            ["lens_correction_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._hls_adjust_metal",
            ["hls_adjust_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        Extension(
            "effect_backends._bokeh_character_metal",
            ["bokeh_character_metal.mm"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
        ),
        *_bokeh_refine_extensions(),
    ],
)
