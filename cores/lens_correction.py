"""lensfun はデータと係数だけに使い、レンズ補正の実行は effect_backends の Metal カーネルで行う。

- 歪曲・倍率色収差・周辺減光の係数は lensfunpy の interpolate_* で取る。
- 縦横比と自動拡大の倍率は lensfunpy に出ていないので、同梱の liblensfun を ctypes で呼んで取る。
  構造体の並びは liblensfun 0.3.4 のものなので、ほかの版では使わない。
- 作った座標と周辺減光は、数点を lensfunpy の結果と照合する。合わなければ使わない。

使えないときは lensfunpy + cv2 の経路で補正する。版が違う、知らないモデル、DB に無い、照合が合わないときは
build_plan が None を返し、Metal が無いときは wrap_modifier が modifier をそのまま返す。
"""
import ctypes as C
import glob
import logging
import os

import numpy as np

from effect_backends import lens_correction_adapter as backend
from effect_backends import lens_correction_reference as model

SUPPORTED_LENSFUN = (0, 3, 4, 0)

# 照合の許容差。lensfun は float の座標を足し込んで作るので、完全には一致しない
_COORD_TOLERANCE_PX = 0.5
_GAIN_TOLERANCE = 0.03

_LF_MODIFY_TCA = 0x01
_LF_MODIFY_DISTORTION = 0x08
_LF_RECTILINEAR = 1
_LF_PF_F32 = 3
_LF_NO_ERROR = 0
_LF_NO_DATABASE = 2     # lf_db_load: システム / ユーザーの DB が無い (同梱の DB だけで足りる)

# Metal の経路で実行時に起こりうる失敗。これ以外 (引数の型や形の誤りなど) は不具合なので握りつぶさない
RUNTIME_ERRORS = (RuntimeError, MemoryError, OSError)


class _LfLens(C.Structure):     # lensfun.h の lfLens の先頭部分 (0.3.4)
    _fields_ = [("Maker", C.c_char_p), ("Model", C.c_char_p), ("MinFocal", C.c_float), ("MaxFocal", C.c_float),
                ("MinAperture", C.c_float), ("MaxAperture", C.c_float), ("Mounts", C.c_void_p),
                ("CenterX", C.c_float), ("CenterY", C.c_float), ("CropFactor", C.c_float),
                ("AspectRatio", C.c_float), ("Type", C.c_int)]


_native = None      # (lib, [(model, _LfLens へのポインタ)])。False = 使えない


def _load_native(lensfunpy):
    """同梱の liblensfun と DB を読む (プロセスで 1 回)。使えなければ False。"""
    global _native
    if _native is not None:
        return _native
    version = tuple(getattr(lensfunpy, "lensfun_version", ()))
    if version != SUPPORTED_LENSFUN:
        logging.warning(f"Lensfun: liblensfun {version} は想定外の版なので、lensfunpy + cv2 で補正します")
        _native = False
        return _native
    try:
        root = os.path.dirname(lensfunpy.__file__)
        # wheel は .dylibs、PyInstaller の .app は __dot__dylibs
        dylibs = (glob.glob(os.path.join(root, ".dylibs", "liblensfun*.dylib"))
                  + glob.glob(os.path.join(root, "__dot__dylibs", "liblensfun*.dylib")))
        if not dylibs:
            raise OSError(f"liblensfun が {root} に無い")
        lib = C.CDLL(dylibs[0])
        V = C.c_void_p
        lib.lf_db_new.restype = V
        lib.lf_db_load.argtypes = [V]
        lib.lf_db_load_file.argtypes = [V, C.c_char_p]
        lib.lf_db_get_lenses.argtypes = [V]
        lib.lf_db_get_lenses.restype = C.POINTER(V)
        lib.lf_modifier_new.argtypes = [V, C.c_float, C.c_int, C.c_int]
        lib.lf_modifier_new.restype = V
        lib.lf_modifier_initialize.argtypes = [V, V, C.c_int, C.c_float, C.c_float, C.c_float, C.c_float,
                                               C.c_int, C.c_int, C.c_int]
        lib.lf_modifier_get_auto_scale.argtypes = [V, C.c_int]
        lib.lf_modifier_get_auto_scale.restype = C.c_float
        lib.lf_modifier_destroy.argtypes = [V]

        # lensfunpy.Database() と同じ順に読む (同梱の DB の後にシステム / ユーザーの DB。後から読んだ方が勝つ)
        db = lib.lf_db_new()
        for path in sorted(glob.glob(os.path.join(root, "db_files", "*.xml"))):
            code = lib.lf_db_load_file(db, os.fsencode(path))
            if code != _LF_NO_ERROR:
                raise OSError(f"DB を読めない (lfError {code}): {path}")
        code = lib.lf_db_load(db)
        if code not in (_LF_NO_ERROR, _LF_NO_DATABASE):
            raise OSError(f"システムの DB を読めない (lfError {code})")
        pointers = lib.lf_db_get_lenses(db)
        lenses = []
        i = 0
        while pointers[i]:
            struct = C.cast(pointers[i], C.POINTER(_LfLens)).contents
            # lensfunpy の Lens.model と同じく、多言語の名前の既定 (先頭) を使う
            lenses.append((struct.Model.decode("utf-8", "replace"), pointers[i]))
            i += 1
        _native = (lib, lenses)
    except (OSError, AttributeError) as exc:    # AttributeError は dylib に関数が無いとき
        logging.warning(f"Lensfun: liblensfun を直接読めないので、lensfunpy + cv2 で補正します ({exc})")
        _native = False
    return _native


def _terms(calib, size):
    values = tuple(float(v) for v in calib.terms)[:size]
    return values + (0.0,) * (size - len(values))


def _auto_scale(lib, pointer, crop, width, height, focal, aperture, distance):
    """歪曲補正の自動拡大の倍率 (lensfunpy の Modifier.initialize の scale=0 と同じ)。"""
    mod = lib.lf_modifier_new(pointer, crop, width, height)
    try:
        lib.lf_modifier_initialize(mod, pointer, _LF_PF_F32, focal, aperture, distance, 1.0, _LF_RECTILINEAR,
                                   _LF_MODIFY_TCA | _LF_MODIFY_DISTORTION, 0)
        return float(lib.lf_modifier_get_auto_scale(mod, 0))
    finally:
        lib.lf_modifier_destroy(mod)


def _mismatch(plan, modifier, gain):
    """lensfunpy の結果との差を、許容差を 1 とした値で返す。gain は (小さい画像の plan, lensfun の隅の倍率)。"""
    w, h = plan.width, plan.height
    worst = 0.0
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 4, h // 3)):
        ref = modifier.apply_subpixel_geometry_distortion(x, y, 1, 1)
        if ref is None:
            # lensfun が座標を作らないときは、座標を動かさない plan だけを認める
            if not (plan.scale == 1.0 and plan.dist_model == 0 and plan.tca_model == 0):
                worst = float("inf")
            break
        mine = model.source_coords(plan, x, y)
        worst = max(worst, float(np.max(np.abs(mine - ref[0, 0]))) / _COORD_TOLERANCE_PX)
    if gain is not None:
        small, reference_gain = gain
        # 円周魚眼の隅は倍率が 0 になるので、相対差の分母は 1 以上にする
        diff = abs(float(model.vignetting_gain(small, 0, 0)) - reference_gain) / max(reference_gain, 1.0)
        worst = max(worst, diff / _GAIN_TOLERANCE)
    return worst


# 周辺減光の照合に使う画像の長辺。lensfunpy は画像全体にしか掛けられないので、小さい画像で隅を比べる
_GAIN_CHECK_SIZE = 65


def _lensfun_corner_gain(lensfunpy, lens, camera_crop, width, height, focal, aperture, distance):
    mod = lensfunpy.Modifier(lens, camera_crop, width, height)
    mod.initialize(focal, aperture, distance, pixel_format=np.float32, flags=lensfunpy.ModifyFlags.VIGNETTING)
    image = np.ones((height, width, 3), np.float32)
    mod.apply_color_modification(image)
    return float(image[0, 0, 0])


def build_plan(lensfunpy, lens, camera_crop, width, height, focal, aperture, distance, modifier, *, fisheye):
    """補正の係数 (LensPlan) を作る。作れなければ None。modifier は初期化済みの lensfunpy.Modifier。"""
    native = _load_native(lensfunpy)
    if not native:
        return None
    lib, lenses = native

    dist = None if fisheye else lens.interpolate_distortion(focal)
    tca = lens.interpolate_tca(focal)
    vig = lens.interpolate_vignetting(focal, aperture, distance)
    dist_model = dist.model.value if dist else 0
    tca_model = tca.model.value if tca else 0
    vig_model = vig.model.value if vig else 0
    if dist_model > model.DIST_PTLENS or tca_model > model.TCA_POLY3 or vig_model > 1:
        logging.warning(f"Lensfun: 知らない補正モデルなので、lensfunpy + cv2 で補正します ({lens.model})")
        return None

    check_w, check_h = (max(2, round(v * _GAIN_CHECK_SIZE / max(width, height))) for v in (width, height))
    corner = (_lensfun_corner_gain(lensfunpy, lens, camera_crop, check_w, check_h, focal, aperture, distance)
              if vig_model else None)

    best = None
    for name, pointer in lenses:
        struct = C.cast(pointer, C.POINTER(_LfLens)).contents
        if name != lens.model or struct.Type != lens.type.value or abs(struct.CropFactor - lens.crop_factor) > 1e-4:
            continue
        scale = 1.0 if fisheye else _auto_scale(lib, pointer, camera_crop, width, height, focal, aperture, distance)
        coefficients = dict(
            scale=scale,
            vig_r2_scale=1.0 / (struct.AspectRatio ** 2 + 1.0),
            dist_model=dist_model, dist=_terms(dist, 3) if dist_model else (0.0,) * 3,
            tca_model=tca_model, tca=_terms(tca, 6) if tca_model else (1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            has_vig=vig_model != 0, vig=_terms(vig, 3) if vig_model else (0.0,) * 3,
        )

        def plan_for(w, h):
            ns = model.pixel_step(w, h, struct.CropFactor, camera_crop, struct.AspectRatio)
            cx, cy = model.optical_center(w, h, ns, lens.center_x, lens.center_y)
            return model.LensPlan(width=w, height=h, ns=ns, cx=cx, cy=cy, **coefficients)

        plan = plan_for(width, height)
        error = _mismatch(plan, modifier, (plan_for(check_w, check_h), corner) if vig_model else None)
        if best is None or error < best[0]:
            best = (error, plan)
        if error <= 0.1:
            break
    if best is None:
        logging.warning(f"Lensfun: 直接読んだ DB にレンズが無いので、lensfunpy + cv2 で補正します ({lens.model})")
        return None
    if best[0] > 1.0:
        logging.warning(f"Lensfun: 係数が lensfun の結果と合わないので、lensfunpy + cv2 で補正します ({lens.model})")
        return None
    return best[1]


class LensCorrection:
    """Metal で実行できる補正。lensfunpy の Modifier の呼び出しはそのまま渡す。"""

    def __init__(self, modifier, plan, *, fisheye):
        self.modifier = modifier
        self.plan = plan
        self.fisheye = fisheye
        self.metal_failed = False   # 一度失敗したら以降は lensfunpy + cv2 (core.modify_lensfun)

    def __getattr__(self, name):
        return getattr(self.__dict__["modifier"], name)

    def capability(self):
        """(周辺減光, 倍率色収差, 歪曲) を補正できるか。lensfun への問い合わせと同じ答え。

        歪曲は、魚眼でなければ較正が無くても True (lensfun は自動拡大の段を常に持つ)。魚眼は歪曲を直さない。
        """
        return (self.plan.has_vig, self.plan.tca_model != 0, not self.fisheye)

    def apply(self, img, is_cm, is_sd, is_gd):
        """core.modify_lensfun と同じ戻り値 (画像, cm, sd, gd)。"""
        cm, sd, gd = self.capability()
        if is_cm and not cm:
            logging.warning("Apply Color Modification is Failed")
            is_cm = False
        # 歪曲と倍率色収差を両方指定したときは、片方でもあれば両方とも True (lensfun の一括の経路と同じ)
        if not (is_sd and is_gd and (sd or gd)):
            if is_sd and not sd:
                logging.warning("Apply Subpixel Distortion is Failed")
                is_sd = False
            if is_gd and not gd:
                logging.warning("Apply Geometry Distortion is Failed")
                is_gd = False
        if not (is_cm or (is_sd and sd) or (is_gd and gd)):
            return (img.copy(), is_cm, is_sd, is_gd)
        out = backend.apply(img, self.plan, vignetting=is_cm, subpixel=is_sd and sd, geometry=is_gd and gd)
        return (out, is_cm, is_sd, is_gd)


def wrap_modifier(lensfunpy, modifier, lens, camera_crop, width, height, focal, aperture, distance, *, fisheye):
    """使えるなら LensCorrection、使えないなら modifier をそのまま返す。"""
    if not backend.native_enabled():
        return modifier
    try:
        plan = build_plan(lensfunpy, lens, camera_crop, width, height, focal, aperture, distance, modifier,
                          fisheye=fisheye)
    except RUNTIME_ERRORS as exc:
        if backend.metal_strict():
            raise
        logging.warning(f"Lensfun: 係数を作れないので、lensfunpy + cv2 で補正します ({exc})")
        return modifier
    return modifier if plan is None else LensCorrection(modifier, plan, fisheye=fisheye)
