# Third Party Notices

Shade Wave is licensed under the GNU General Public License
version 3 or later. This file records notable third-party code, ports,
algorithms, and bundled components that require attribution or separate terms.

This notice file is not exhaustive for every transitive Python or conda package
in a local development environment. Binary distributions should additionally
include the license notices generated from the exact bundled environment.

## Non-Commercial Components (Summary)

Shade Wave itself is GPL-3.0-or-later, but **several AI model weights it uses
are restricted to non-commercial use**. Shade Wave is therefore distributed for
non-commercial use.

In a development checkout these weights are fetched separately by `setup.sh`
into `checkpoints/`. **The macOS `.app` built by
`scripts/build_macos_app_pyinstaller.py` copies the whole `checkpoints/`
directory into the bundle**, so a packaged build *does* contain them. The
weights are separate data files aggregated with the program (not part of the
GPL-licensed source), and their own terms (CC BY-NC 4.0 etc.) apply to them:
a packaged build may only be distributed non-commercially, with the
attributions in this file.

| Component | Used by | Why it is non-commercial |
|---|---|---|
| nagi_denoise weights (NagiV2-L) | `helpers/nagi_denoise_helper.py` | Weights are CC BY-NC 4.0 (trained on the PolyU Real-World Noisy Images Dataset) |
| facer face parsing `farl/lapa/448` | `helpers/facer_helper.py` | Fine-tuned on the **LaPa** dataset, licensed for non-commercial purposes only |
| facer face detector RetinaFace `mobilenet0.25` | `helpers/facer_helper.py` | Trained on **WIDER FACE**, commonly listed as CC BY-NC-ND (the official page could not be checked) |

The source code of these projects is permissively licensed (Apache-2.0 / MIT);
the restriction comes from the weights or from their training data. A
commercial release would have to replace or retrain these models.

Components that look restrictive but are **not** used in a restrictive way are
listed under "External AI and Image Processing Projects" (Depth Pro, GFPGAN).

## RawTherapee

Files:

- `external/libraw_enhanced/core/cpu_accelerator.cpp`
- `external/libraw_enhanced/core/metal/demosaic_bayer_amaze.metal`
- `external/libraw_enhanced/core/metal/demosaic_xtrans_1pass.metal`
- `external/libraw_enhanced/core/metal/demosaic_xtrans_3pass.metal`

These files contain demosaicing implementations ported from or derived from
RawTherapee algorithms, including AMaZE and X-Trans demosaicing paths.

RawTherapee is licensed under the GNU General Public License version 3.
Because these ports are integrated into `libraw_enhanced`, `libraw_enhanced`
is licensed as GPL-3.0-or-later in this repository.

Upstream: https://github.com/RawTherapee/RawTherapee

## LibRaw

`external/libraw_enhanced` links against and vendors/builds LibRaw.
LibRaw is distributed under a dual license: LGPL-2.1 and CDDL-1.0.
This project uses LibRaw under the LGPL-2.1 terms unless a distribution
explicitly documents otherwise.

Upstream: https://www.libraw.org/

## Lensfun and lensfunpy

Lens correction uses `lensfunpy`, a Python wrapper around the Lensfun lens
database and correction library.

`lensfunpy` is licensed under the MIT License.
Lensfun is licensed under LGPL-3.0-or-later. Binary distributions that bundle
`lensfunpy`, `liblensfun`, or Lensfun database files must include the license
texts and notices from the exact bundled packages.

How they are used:

- The distortion, lateral chromatic aberration and vignetting coefficients come
  from the Lensfun database, interpolated by Lensfun (through `lensfunpy`).
- On macOS the pixel work is done by Shade Wave's own Metal kernel
  (`effect_backends/lens_correction_metal.mm`), written from the model
  definitions in the public Lensfun documentation; no Lensfun source or binary
  code is copied. `cores/lens_correction.py` calls the unmodified `liblensfun`
  shipped with `lensfunpy` at run time (ctypes) for the lens aspect ratio and
  the automatic scale. Elsewhere `lensfunpy` computes the correction as before.
- Because `liblensfun` is LGPL, keep it a separate, replaceable dynamic library
  in binary distributions; do not link it statically or merge its code into
  Shade Wave.

Upstreams:

- https://github.com/letmaik/lensfunpy
- https://github.com/lensfun/lensfun
- https://lensfun.github.io/manual/latest/ (model definitions)

## Adobe DNG SDK

Files:

- `cores/dng_temperature.py`

`cores/dng_temperature.py` is based on the DNG SDK temperature/tint conversion
logic and black-body lookup table. The DNG SDK License Agreement grants a
non-exclusive, worldwide, royalty-free license to use, reproduce, prepare
derivative works from, publicly display, publicly perform, distribute, and
sublicense the SDK software for any purpose, subject to its restrictions.
The license text provided with DNG SDK 1.7.1 is reproduced in
`licenses/DNG_SDK_LICENSE.txt`.

Required notice summary:

- Do not remove copyright or other notices included in the DNG SDK software or
  documentation.
- Include those notices in copies of DNG SDK software distributed in
  human-readable format.
- Adobe and the DNG logo are Adobe trademarks and may not be used to endorse or
  promote a product without separate permission.
- If distributing the SDK software in a commercial product, the distributor
  agrees to defend, indemnify, and hold harmless Adobe against claims arising
  out of that distribution.

The DNG SDK license is separate from the DNG File Format Specification patent
license.

Upstream: https://helpx.adobe.com/camera-raw/digital-negative.html

## Colour Science for Python

Files:

- `effect_backends/colour_functions_reference.py`
- `effect_backends/colour_functions_adapter.py`
- `effect_backends/colour_functions_cpu.c`
- `effect_backends/colour_functions_capi.h`
- `effect_backends/colour_functions_pybind.cpp`

The Python reference implementation and native fused display-transform backend
implement a subset of Colour Science compatible colour-space conversion
behaviour and data. Colour Science for Python is licensed under BSD-3-Clause.

Copyright 2013 Colour Developers.

Upstream: https://github.com/colour-science/colour

## External AI and Image Processing Projects

The repository setup can clone or install optional external projects under
`external/`. Their license terms remain separate from Shade Wave's project
license and must be included when those projects, model weights, or binaries
are redistributed.

- `checkpoints/sam3.1-mlx` (SAM 3.1 weights, converted by `mlx-community/sam3.1-bf16`
  from `facebook/sam3.1`): Meta SAM License. Commercial use is permitted; the
  license adds trade-control restrictions (no ITAR / military uses).
- `external/depth_pro`: Apple sample-code license in
  `external/depth_pro/LICENSE`. The upstream README states that **the model
  weights are released under the same LICENSE**, and Shade Wave loads the
  weights fetched by `external/depth_pro/get_pretrained_models.sh` from
  `ml-site.cdn-apple.com` (`external/depth_pro/checkpoints/depth_pro.pt`).
  **Note:** the Hugging Face copies (`apple/DepthPro`, `apple/DepthPro-hf`)
  are distributed under the *Apple Machine Learning Research Model License*
  (`apple-amlr`), which permits research purposes only. Do not switch the
  weight source to Hugging Face without re-checking this notice.
- `external/nagi_denoise`: Apache-2.0 for the source; the trained weights are
  **CC BY-NC 4.0** (non-commercial). See the nagi_denoise section below.
- `external/radiance_codec`: see the upstream project notice.
- `external/radiance_denoise`: see the upstream project notice.
- `external/demosaicnet_torch`: PyTorch port by gfacciol of Gharbi et al.,
  "Deep Joint Demosaicking and Denoising" (SIGGRAPH Asia 2016). The original
  `mgharbi/demosaicnet` is **MIT**; the port repository itself carries **no
  license file**, so its terms are unstated (not a non-commercial restriction,
  but redistribution of the port code is not explicitly permitted).

## nagi_denoise (NagiV2)

The `helpers/nagi_denoise_helper.py` AI noise reduction path uses the
**nagi_denoise** project (NagiV2-L), cloned to `external/nagi_denoise` by
`setup.sh`, with weights fetched from
https://huggingface.co/uniuyuni/nagi_denoise into
`./checkpoints/nagi_denoise/` (`nagi_v2_l_ft2_final.pt` and the Core ML
`nagi_v2_l_ft2_t768_fp16.mlpackage`).

Code and weights are licensed **separately**:

- source code: **Apache-2.0** (`external/nagi_denoise/LICENSE`).
- trained model weights, including the exported Core ML packages:
  **CC BY-NC 4.0**, i.e. **non-commercial use only**
  (`external/nagi_denoise/MODEL_LICENSE`). The restriction comes from the
  PolyU Real-World Noisy Images Dataset used in training; `MODEL_LICENSE`
  explains how to retrain without it for commercially usable weights.

A commercial release of Shade Wave must therefore not bundle or ship these
weights as-is. `external/nagi_denoise/NOTICE` additionally attributes NAFNet
(MIT) and SCUNet (Apache-2.0), which are vendored there as benchmark
comparators and are not part of the inference path.

Upstream: https://github.com/uniuyuni/nagi_denoise

## facer (face detection and face parsing)

`helpers/facer_helper.py` (used by `cores/mask2/inference_runtime.py` for face
masks) uses the **facer** library with two weight files in
`./checkpoints/facer/`:

- `face_parsing.farl.lapa.main_ema_136500_jit191.pt` — FaRL backbone
  fine-tuned for face parsing on the **LaPa** dataset. LaPa is "made freely
  available ... for non-commercial purposes such as academic research,
  teaching, scientific publications, or personal experimentation".
  **Treated as non-commercial.**
- `mobilenet0.25_Final.pth` — RetinaFace detector (biubug6/Pytorch_Retinaface)
  trained on **WIDER FACE**, which is commonly listed as CC BY-NC-ND.
  **Treated as non-commercial.**

Code licenses: facer (MIT), FaRL (MIT), Pytorch_Retinaface (MIT). FaRL's
pre-training set LAION-Face is distributed as an ID list under CC BY 4.0.

Upstreams:

- https://github.com/FacePerceiver/facer
- https://github.com/FacePerceiver/FaRL
- https://github.com/biubug6/Pytorch_Retinaface
- https://github.com/jd-opensource/lapa-dataset

## Real-ESRGAN and GFPGAN

`helpers/realesrgan_helper.py` (called from `utils/aiutils.py`) uses
**Real-ESRGAN** (BSD-3-Clause) with weights from the xinntao/Real-ESRGAN
releases.

The same helper contains an optional **GFPGAN** face-enhancement path
(`face_enhance=True`). GFPGAN's repository is Apache-2.0 overall, but it
includes code under the **NVIDIA Source Code License** (StyleGAN2,
non-commercial) and code derived from DFDNet (**CC BY-NC-SA 4.0**), and its
weights are trained on FFHQ. **The application never enables this path**
(`face_enhance` defaults to `False`; only the module's `__main__` demo sets it),
and the `gfpgan` package is not part of the runtime environment. If the path is
ever enabled, add GFPGAN to the non-commercial summary above.

Upstreams:

- https://github.com/xinntao/Real-ESRGAN
- https://github.com/TencentARC/GFPGAN

## nagi_inpaint2 (object removal, v2)

AI Erase (`effects.InpaintEffect`) runs locally through
`helpers/nagi_inpaint2_helper.py`, which imports the **nagi_inpaint2** project
cloned by `setup.sh` into `external/nagi_inpaint2`
(https://github.com/uniuyuni/nagi_inpaint2, source under its own license).
Its weights (14 files, 4.47 GB, listed with pinned revisions and sha256 in
`external/nagi_inpaint2/nagi_inpaint2/assets.py`) are fetched into
`checkpoints/nagi_inpaint2/`. Components:

- LaMa (big-lama) — **Apache-2.0** (see the LaMa section below)
- YOEO (`unhzyx/yoeo`) — **Apache-2.0**
- Stable Diffusion 1.5 inpainting VAE / text encoder / scheduler
  (`stable-diffusion-v1-5/stable-diffusion-inpainting`) —
  **CreativeML OpenRAIL-M**: commercial use is permitted, subject to the
  use-based restrictions in Attachment A of that license, which must be passed
  on to users.

No non-commercial component is involved. The weights are bundled in a
packaged `.app` together with the rest of `checkpoints/`; include the
OpenRAIL-M license text and its use restrictions when distributing such a build.

## LaMa (big-lama)

nagi_inpaint2 (above) uses the **big-lama** model as one of its two removal
engines, loaded from `./checkpoints/nagi_inpaint2/big-lama.pt` (TorchScript
weights, distributed by enesmsahin/simple-lama-inpainting). LaMa ("Resolution-robust Large Mask Inpainting with
Fourier Convolutions", Suvorov et al.) is published by advimman/lama under the
**Apache License 2.0**. The model weights and the LaMa source carry their own
Apache-2.0 terms; include them when redistributing the weights or a packaged
build that bundles them. Upstream: https://github.com/advimman/lama

The surrounding framework (cropping, perceptual-space mapping, Poisson
compositing, ShadeWave integration) is nagi_inpaint2 and is not part of big-lama.

## Packaging Notes

The macOS `.app` bundle can include dynamic libraries from the pixi/conda
environment. Licenses such as LGPL, MPL, GPL-with-exception, and other notices
may apply to bundled runtime libraries. In particular, HEIF/JXL/TIFF/EXR/VIPS
support may pull in codec libraries with their own redistribution requirements.
