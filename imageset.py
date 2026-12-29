
import cv2
import time
import numpy as np
import logging
import io
import errno
import os
import tempfile
from copy import deepcopy
import re
from functools import partial
from multiprocessing import shared_memory
import importlib.metadata
from PIL import Image as PILImage, ImageOps as PILImageOps, ImageCms
import base64
import pyvips

import libraw_enhanced as lre
try:
    from libraw_enhanced.constants import LibRawError
except ModuleNotFoundError:
    from libraw_enhanced.libraw_enhanced.constants import LibRawError
import config
import define
import file_cache_system
import params
from cores.dcp_profile import DCPReader, DCPProcessor
import cores.bit_depth_expansion as bit_depth_expansion
import cores.core as core
from cores import decode_profile, hot_pixel_table, sensor_evidence
import cores.icc_profile as icc_profile
from effect_backends import colour_functions_adapter as colour_functions
import cores.color as color
from enums import ImageFidelity, LoadStage
from utils import perf_trace
from utils import embedded_preview

def _log_lre_info():
    try:
        # metadata からバージョンを取得 (pip install されている場合)
        v = importlib.metadata.version("libraw_enhanced")
        logging.info(f"libraw_enhanced version: {v} (from metadata)")
    except importlib.metadata.PackageNotFoundError:
        try:
            logging.info(f"libraw_enhanced version: {lre.__version__} (from module)")
        except AttributeError:
            logging.warning("libraw_enhanced version attribute not found. Installation might be corrupted.")
    logging.info(f"libraw_enhanced file path: {lre.__file__}")

_log_lre_info()

_LIBRAW_ERROR_CODE_RE = re.compile(r":\s*(-?\d+)\s*$")
_LRE_CORE_ERROR_TYPES = tuple(
    error_type
    for error_type in (
        getattr(getattr(lre, "_core", None), "LibRawError", None),
        getattr(getattr(lre, "_core", None), "LibRawInvalidArgument", None),
        getattr(getattr(lre, "_core", None), "LibRawOutOfRange", None),
    )
    if isinstance(error_type, type) and issubclass(error_type, BaseException)
)
_LRE_LOAD_ERROR_TYPES = (FileNotFoundError, RuntimeError) + _LRE_CORE_ERROR_TYPES


def _libraw_enhanced_error_code(exc):
    match = _LIBRAW_ERROR_CODE_RE.search(str(exc))
    if not match:
        return None
    try:
        return LibRawError(int(match.group(1)))
    except ValueError:
        return None


def _is_libraw_enhanced_unsupported_or_io_error(exc):
    if isinstance(exc, FileNotFoundError):
        return True
    error_code = _libraw_enhanced_error_code(exc)
    return error_code in {
        LibRawError.FILE_UNSUPPORTED,
        LibRawError.IO_ERROR,
    }

# これより大きい画素だけ memmap にする。ディスク I/O コストとメモリ常駐コストのトレードオフから 32MB。
# 24MP データを多数キャッシュする実運用を想定（max_cache_size=100、float32 換算で
# 1 枚 288MB のため、閾値を高くすると数 GB 級の RAM を消費し得る）。
MEMMAP_MIN_BYTES = 32 * 1024 * 1024

_TRANSFER_PREFIX = "shadewave-img-"
# 名前は <prefix><作ったプロセスの PID>-<mkstemp の 8 文字>.raw。PID の無いものは以前の版の名前
_TRANSFER_NAME_RE = re.compile(_TRANSFER_PREFIX + r"(?:(\d+)-)?[a-z0-9_]{8}\.raw")
_STALE_UNNAMED_SECONDS = 3600     # 受け渡しは数秒で終わる

def _process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

def remove_stale_transfer_files():
    """強制終了などで残った受け渡しの一時ファイルを消す (起動時に 1 回)。
    作ったプロセスが生きているもの (動いている別の ShadeWave) は残す。PID の無い名前は持ち主を
    確かめられないので、古いものだけ消す。
    """
    try:
        directory = tempfile.gettempdir()
        names = os.listdir(directory)
    except OSError:     # 掃除の失敗で起動を止めない
        logging.warning("受け渡しの一時ファイルの置き場を読めません", exc_info=True)
        return
    for name in names:
        match = _TRANSFER_NAME_RE.fullmatch(name)
        if not match:
            continue
        path = os.path.join(directory, name)
        try:
            if match.group(1):
                if _process_alive(int(match.group(1))):
                    continue
            elif time.time() - os.path.getmtime(path) < _STALE_UNNAMED_SECONDS:
                continue
            os.unlink(path)
            logging.info("残っていた受け渡しの一時ファイルを消しました: %s", path)
        except OSError:
            logging.warning("受け渡しの一時ファイルを消せません: %s", path, exc_info=True)

def _write_transfer_file(img):
    fd, path = tempfile.mkstemp(prefix=f"{_TRANSFER_PREFIX}{os.getpid()}-", suffix=".raw")
    try:
        with os.fdopen(fd, "wb") as f:
            img.tofile(f)
        # tofile は末尾の書き損じを知らせないことがある。短いファイルは memmap が 0 で埋めて開くので、ここで確かめる
        if os.path.getsize(path) != img.nbytes:
            raise OSError(errno.ENOSPC, "受け渡しの一時ファイルが途中で切れた", path)
    except BaseException:
        os.unlink(path)
        raise
    return path

def imageset_to_file(imgset):
    """
    ImageSetの画素を一時ファイルに書く (別プロセスへの受け渡し)。受け取り側が memmap で開いてすぐ消す。
    一時ファイルに書けないとき (ディスクが一杯など) は共有メモリで渡し、path の代わりにその名前を返す。
    """
    try:
        path = _write_transfer_file(imgset.img)
    except OSError:
        logging.exception("受け渡しの一時ファイルに書けないので、共有メモリで渡します: %s", imgset.file_path)
        shm = shared_memory.SharedMemory(create=True, size=imgset.img.nbytes)
        np.ndarray(imgset.img.shape, dtype=imgset.img.dtype, buffer=shm.buf)[:] = imgset.img
        path = shm.name
        shm.close()
    fid = getattr(imgset, "fidelity", ImageFidelity.FULL)
    fid_val = fid.value if isinstance(fid, ImageFidelity) else str(fid)
    return (imgset.file_path, path, imgset.img.shape, imgset.img.dtype, fid_val,
            getattr(imgset, "sensor_evidence", None))

def file_to_imageset(file_path, path, shape, dtype, *rest):
    """
    imageset_to_file の戻り値からImageSetを作成する。img は memmap (画素は写さない)。
    MEMMAP_MIN_BYTES 以下の画像は通常の配列にする。
    rest[0]: fidelity 文字列（'preview' / 'full'）。
    旧6タプル (…, fidelity, raw_half_bool) の末尾 bool は無視する。
    旧 (raw_half_bool, fidelity) 順も rest の型で判別して吸収する。
    """
    in_shared_memory = not os.path.isabs(path)     # 一時ファイルに書けなかったときは共有メモリの名前
    if in_shared_memory:
        shm = shared_memory.SharedMemory(name=path)
        try:
            img = np.array(np.ndarray(shape, dtype=dtype, buffer=shm.buf))
        finally:
            shm.close()
            shm.unlink()
    else:
        # 名前は開いたらすぐ消す。中身は memmap が解放されるまで残り、解放と一緒に消える。
        try:
            img = np.memmap(path, dtype=dtype, mode="r+", shape=shape)
        finally:
            os.unlink(path)
        if img.nbytes <= MEMMAP_MIN_BYTES:
            img = np.array(img)
    field_a = rest[0] if len(rest) > 0 else None
    field_b = rest[1] if len(rest) > 1 else None
    if isinstance(field_a, bool) and isinstance(field_b, str):
        field_a, field_b = field_b, None
    elif isinstance(field_b, bool):
        field_b = None

    fidelity_val = None
    if field_a is not None and isinstance(field_a, str) and field_a in (
        ImageFidelity.PREVIEW.value,
        ImageFidelity.FULL.value,
    ):
        fidelity_val = field_a
    elif field_b is not None and isinstance(field_b, str):
        fidelity_val = field_b
    elif field_a is not None or field_b is not None:
        fidelity_val = field_a if isinstance(field_a, str) else field_b

    # ImageSetを作成
    imgset = ImageSet()
    imgset.file_path = file_path
    imgset.img = img
    # ディスクに書けなかった画像は UI 側でも memmap にしない (書き込み中に一杯になると落ちる)
    imgset.keep_in_memory = in_shared_memory
    if fidelity_val is not None:
        try:
            imgset.fidelity = ImageFidelity(fidelity_val)
        except ValueError:
            imgset.fidelity = ImageFidelity.FULL
    else:
        imgset.fidelity = ImageFidelity.FULL

    imgset.sensor_evidence = next((field for field in rest if isinstance(field, dict)), None)
    return imgset

class ImageSet:
    FORWARDMATRIX1 = np.array([
        [0.429000, 0.447800, 0.087600],
        [0.174400, 0.804300, 0.021300],
        [0.048700, 0.000600, 0.775700],
    ])
    FORWARDMATRIX2 = np.array([
        [0.397000, 0.418000, 0.149300],
        [0.219000, 0.743600, 0.044100],
        [0.102100, 0.001700, 0.721300],
    ])

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.file_path = None
        self.img = None
        self.fidelity = ImageFidelity.FULL
        self.color_space = 'ProPhoto RGB'
        self.sensor_evidence = None
        self.load_error = None    # RAW のフルデコードに失敗した原因

    def _black(self, in_img, black_level):
        in_img[in_img < black_level] = black_level
        out_img = in_img - black_level
        return out_img
    
    def _apply_whitebalance(self, img_array, raw, exif_data, param):
        #wb = raw.camera_whitebalance
        #wb = np.array([wb[0], wb[1], wb[2]], dtype=np.float32)/1024.0
        gl, rl, bl = exif_data.get('WB_GRBLevels', "1024 1024 1024").split(' ')
        wb = np.array([int(rl), int(gl), int(bl)], dtype=np.float32) / 1024.0

        wb[1] = np.sqrt(wb[1])
        #img_array /= wb
        params.set_temperature_to_param(param, *core.invert_RGB2TempTint(wb))
        return img_array

    def _override_exif_size_from_raw_geometry(self, raw, exif_data, half_size=False):
        """
        LibRaw側の最終出力ジオメトリで EXIF サイズ情報を補正する。
        まずは Fuji honeycomb のようなセンサー固有変換に対応。
        """
        try:
            geometry = raw.get_output_geometry(half_size=half_size)
            if not geometry.get("is_fuji_rotated_output", False):
                return

            width = int(geometry.get("width", 0))
            height = int(geometry.get("height", 0))
            if width <= 0 or height <= 0:
                return

            top, left, _, _ = core.get_exif_image_size(exif_data)
            core.set_exif_image_size(exif_data, top, left, width, height)
            logging.info(f"EXIF size overridden by raw geometry: {width}x{height}")
        except Exception as e:
            logging.warning(f"Failed to override EXIF size from raw geometry: {e}")

    def _fuji_layout_requests_geometry_probe(self, exif_data):
        """
        ExifTool の RAF:FujiLayout から LibRaw の fuji_width 判定を再現する。
        LibRaw parse_fuji(): fuji_width = !(second_layout_byte & 8)
        """
        layout = exif_data.get("FujiLayout")
        if layout is None:
            return None
        if isinstance(layout, str):
            parts = layout.replace(",", " ").split()
        elif isinstance(layout, (list, tuple)):
            parts = list(layout)
        else:
            return None
        if len(parts) < 2:
            return None
        try:
            second = int(parts[1])
        except (TypeError, ValueError):
            return None
        return (second & 8) == 0

    def _needs_raw_preview_geometry_probe(self, exif_data):
        """
        EXIFだけでRAW出力サイズが確定できない場合にだけ、重いLibRaw geometry probeを行う。
        Fuji Super CCD honeycomb は RAF:FujiLayout から判別し、該当時だけ probe する。
        """
        make = str(exif_data.get('Make', '') or '').upper()
        if 'FUJI' in make:
            fuji_layout_probe = self._fuji_layout_requests_geometry_probe(exif_data)
            if fuji_layout_probe is not None:
                return fuji_layout_probe
        if any(exif_data.get(tag) for tag in ("RawImageCroppedSize", "RawImageSize", "FullImageSize")):
            return False
        try:
            core.get_exif_image_size(exif_data)
            return False
        except Exception:
            return True

    def _delete_exif_orientation(self, exif_data):
        top, left, width, height = core.get_exif_image_size_with_orientation(exif_data)
        core.set_exif_image_size(exif_data, top, left, width, height)
        if exif_data.get("Orientation", None) is not None:
            del exif_data["Orientation"]

        return (top, left, width, height)


    def _load_raw_preview(self, raw, file_path, exif_data, param):
        t0 = time.perf_counter()
        perf_trace.event("raw_preview.enter")
        try:
            # Fuji honeycomb などセンサー固有ジオメトリをプレビューにも反映する必要があるのは
            # Fuji 機のみ。他社機では _override_exif_size_from_raw_geometry が早期 return するだけ
            # なので、ここで lre.imread を呼ぶ価値はない。Make を見て Fuji の場合だけ raw を開く。
            make = str(exif_data.get('Make', '') or '').upper()
            if 'FUJI' in make and self._needs_raw_preview_geometry_probe(exif_data):
                if raw is not None:
                    self._override_exif_size_from_raw_geometry(raw, exif_data, half_size=False)
                else:
                    try:
                        with lre.imread(file_path) as raw_for_geometry:
                            self._override_exif_size_from_raw_geometry(
                                raw_for_geometry, exif_data, half_size=False
                            )
                    except Exception as e:
                        logging.warning(f"Failed to load raw for preview geometry: {e}")

            # exifのプレビューを展開
            preview_base64 = None
            for key in ('PreviewImage', 'JpgFromRaw', 'PreviewTIFF', 'OtherImage'):
                preview_base64 = exif_data.get(key, None)
                if preview_base64 is not None:
                    break
            if preview_base64 is not None:
                decode = base64.b64decode(preview_base64[7:])
                # PEF/ARW/NEF 等は埋め込み JPEG に Orientation が無いので RAW 本体の向きを使う
                img_array = embedded_preview.decode_embedded_preview(decode, exif_data.get("Orientation"))
                img_size = [int(img_array.shape[1]), int(img_array.shape[0])]

                t1 = time.perf_counter()
                logging.info(f"PERF: Preview image decoded. {t1-t0:.4f}s Size: {tuple(img_size)}")
                perf_trace.event("raw_preview.jpeg_decoded", size=img_size)
            else:
                img_array = None
                #raise ValueError(f"Unsupported thumbnail format.")
                t1 = time.perf_counter()
                logging.warning(f"Preview image not found.")

            if img_array is not None:
                # ガンマ補正は resize より先に「小さい配列」のうちにかけて演算量を削減する。
                # INTER_AREA は線形空間で重み付き平均する補間なので、本来 gamma decode 済みの値で
                # 補間する方が物理的にも正しい。
                if img_array.dtype == np.uint8:
                    img_array = color.sRGB_to_linear_LUT(img_array)
                else:
                    img_array = core.convert_to_float32(img_array)
                    img_array = color.rgb_gamma_decode(img_array, 'sRGB') # ガンマ補正だけは必須
                self.color_space = 'sRGB'
                t2 = time.perf_counter()
                logging.info(f"PERF: Color conversion took {t2-t1:.4f}s")
                perf_trace.event("raw_preview.gamma_done")

                # ホワイトバランス定義（小さい配列のうちに）
                img_array = self._apply_whitebalance(img_array, raw, exif_data, param)

                # クロップとexifデータの回転
                _, _, width, height = self._delete_exif_orientation(exif_data)

                # RAW画像のサイズに合わせてリサイズ（INTER_AREAは縮小時にノイズを低減）
                img_array = cv2.resize(img_array, (width, height), interpolation=cv2.INTER_AREA)
                t3 = time.perf_counter()
                logging.info(f"PERF: Resize took {t3-t2:.4f}s. Target size: {width}x{height}")
                perf_trace.event("raw_preview.resize_done", width=int(width), height=int(height))
            else:
                # プレビューがない場合は、サイズだけ合わせた黒画像を作る
                _, _, width, height = self._delete_exif_orientation(exif_data)
                img_array = np.zeros((height, width, 3), dtype=np.float32)
                self._apply_whitebalance(img_array, raw, exif_data, param)

            # 自動露出調整値を適当に設定する
            param['rgb_or_raw'] = 'rgb'
            param['auto_exposure'] = -2.0
            # 埋め込み JPEG は表示基準 (白 = 1.0) なので、出力段のハイライト肩は掛けない。
            param['scene_referred'] = False

            # 情報の設定
            params.set_image_param(param, img_array)
            param['lens_modifier'] = False
            param['exif_data'] = exif_data

            # 正方形にする
            #img_array = core.adjust_shape_to_square(img_array)

            # 描画用に設定
            self.img = img_array
            self.fidelity = ImageFidelity.PREVIEW
            
            logging.info(f"PERF: _load_raw_preview finished. Shape: {img_array.shape}")
            perf_trace.event("raw_preview.done")

        except Exception as e:
            logging.error(f"raw error {file_path} {e}")
            perf_trace.event("raw_preview.error", error=str(e))

        return (file_path, self, exif_data, param, LoadStage.FIRST_PAINTABLE)

    def _load_raw_full(self, raw, file_path, exif_data, param):
        file_path, imgset, exif_data, param = self._load_raw_process(raw, file_path, exif_data, param)
        if imgset.img is None:
            cause = imgset.load_error
            raise RuntimeError(f"RAW のフルデコードに失敗: {file_path}: {type(cause).__name__}: {cause}") from cause
        return (file_path, imageset_to_file(imgset), exif_data, param, LoadStage.FULL_DECODE)
                             
    def _load_raw_process(self, raw, file_path, exif_data, param):
        self.sensor_evidence = {"state": "unavailable", "reason": "RAW unpack did not complete"}
        raw = None
        try:
            raw = lre.imread(file_path)
            # Snapshot unpacked sensor coordinates before postprocessing changes state.
            try:
                self.sensor_evidence = sensor_evidence.collect(raw, file_path)
            except Exception as exc:
                self.sensor_evidence = {
                    "state": "unavailable",
                    "reason": f"sensor metadata collection failed: {type(exc).__name__}",
                }
            self._override_exif_size_from_raw_geometry(raw, exif_data, half_size=False)

            # AI demosaicフラグ
            ai_demosaic = config.get_config('ai_demosaic')
            if ai_demosaic:
                # preprocess=True はモザイクまでで返るので、デフリンジは掛からない
                logging.warning("AI Demosaic is ENABLED: defringe is not applied.")

            # デモザイク、AI demosaicするときは preprocessだけ
            # AI demosaic の経路は修復の記録を返せず自動露出を合わせられないので、修復しない
            hot_pixels = None if ai_demosaic else hot_pixel_table.lookup(exif_data, raw)
            img_array = decode_profile.decode(raw, preprocess=ai_demosaic, hot_pixels=hot_pixels)
            try:
                self.sensor_evidence["signal_metadata"] = deepcopy(raw.signal_metadata)
            except Exception as exc:
                self.sensor_evidence["signal_metadata"] = {
                    "state": "unavailable",
                    "reason": f"signal metadata unavailable: {type(exc).__name__}",
                }
            print(f"[DEBUG] postprocess min={img_array.min()} max={img_array.max()}")
            
            if ai_demosaic:
                from helpers.demosaicnet_helper import init_demosaicnet, inference_demosaicnet_with_log_tonemap, find_xtrans_offset

                # NOTE: noiselevel=0.0 を使用する。暗い画像でnoiselevel=0.3にすると
                # DemosaicNetがGチャンネルを負値にするため紫色になる。
                # (信号が0.01~0.02なのに対しnoise=0.3では信号対ノイズ比が極低になる)
                model_info = init_demosaicnet(mosaic_type='xtrans' if raw.is_xtrans else 'bayer',
                                              noiselevel=0.0, tile_size=512, device='mps')

                # オフセットを指定してlibrawのパターンと合わせる
                if raw.is_xtrans:
                    offset_y, offset_x = 2, 2
                    #offset_y, offset_x = find_xtrans_offset(model_info, img_array)
                else:
                    offset_y, offset_x = raw.get_bayer_pattern_offset()

                # NOTE: 暗部が破綻するので一旦増幅して、デモザイク後に復元する
                # k は utils.aiutils.LOG1P_TONEMAP_K_DEFAULT（demosaicnet_helper 内で使用）
                img_array = inference_demosaicnet_with_log_tonemap(
                    model_info,
                    img_array,
                    out_dtype=np.float32,
                    offset_y=offset_y,
                    offset_x=offset_x,
                )

                # ハイライト復元
                # RawImage に公開 API が無いので内部の wrapper (旧復元) を直接呼ぶ。V10L はこの経路では使えない。
                img_array = raw._wrapper.recover_highlights(np.ascontiguousarray(img_array, np.float32))  # threshold=-1 で自動

                img_array = decode_profile.apply_profile_stage(img_array, raw.color_matrix_prophoto, inplace=True)

            # クロップとexifデータの回転
            top, left, width, height = self._delete_exif_orientation(exif_data)

            # サイズを整える（フル解像）
            cheight = height
            cwidth = width
            if cwidth > cheight:
                img_array = img_array[:cheight, :cwidth]
            else:
                # 回転させる。np.rot90 の view のまま後段に渡すと並びに沿わない走査になって遅いので、ここで連続配列にする。
                # np.rot90(img)[-cheight:, :cwidth] と同じ画素を、切り出してから cv2 で回して 1 回の写しで作る
                img_array = cv2.rotate(img_array[:cwidth, :cheight], cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            # ホワイトバランス定義
            img_array = self._apply_whitebalance(img_array, raw, exif_data, param)

            # 明るさ補正
            Ev = 0
            if config.get_config('raw_auto_exposure') == True:
                # ホットピクセルを直しても自動露出の明るさは直す前と同じにする
                unrepaired = None
                if hot_pixels is not None:
                    rows, cols = (cheight, cwidth) if cwidth > cheight else (cwidth, cheight)
                    unrepaired = decode_profile.unrepaired_pixels(raw, rows, cols)
                # 太陽を明るくする処理でも画面全体の明るさを変えない (回転済みなら decode の向きの view を渡す)
                sensor_view = img_array if cwidth > cheight else np.rot90(img_array, -1)
                with decode_profile.without_sun_glow(raw, sensor_view):
                    Ev = 0.75 * core.calc_raw_auto_ev(img_array, unrepaired)
                
                # ここで補正
                img_array *= 2.0 ** Ev   # core.adjust_exposure と同じ式を写しを作らずに
                #img_array = core.apply_level_adjustment(img_array, 10)

            param['rgb_or_raw'] = 'raw'
            param['auto_exposure'] = -Ev # 補正は逆方向
            # RAW のフルデコードはシーン基準 (1.0 を超える HDR を持つ) なので出力段のハイライト肩の対象。
            param['scene_referred'] = True
            # デコーダーが倍率色収差を推定して補正したか (推定が skipped / failed、または走らない経路は False)。
            # True の画像には lensfun の TCA を重ねて掛けない
            lca_field = getattr(raw, 'lateral_ca_field', None)
            param['lateral_ca_applied'] = bool(lca_field) and lca_field.get('status') == 'ok'
            
            # 情報の設定
            params.set_image_param(param, img_array)
            param['lens_modifier'] = True
            param['exif_data'] = exif_data

            # 正方形にする
            #img_array = core.adjust_shape_to_square(img_array)

            # 描画用に設定 (既に連続配列なら写しを作らない)
            self.img = np.ascontiguousarray(img_array)
            self.fidelity = ImageFidelity.FULL

        except _LRE_LOAD_ERROR_TYPES as e:
            self.load_error = e
            if _is_libraw_enhanced_unsupported_or_io_error(e):
                logging.warning("file is not supported " + file_path)
            else:
                logging.error(e)
        
        except Exception as e:
            self.load_error = e
            logging.error(e)

        finally:
            if raw is not None:
                raw.close()

        return (file_path, self, exif_data, param)

    def _load_rgb(self, raw, file_path, exif_data, param):
        perf_trace.event("rgb_load.enter")
        # RGB画像で読み込んでみる
        with pyvips.Image.new_from_file(file_path) as vips_image:
            # EXIF Orientation を画素に反映する（new_from_file は自動回転しない）。
            # libvips 自身が読んだ向きで回すので、デコーダ側で回転済みの形式 (HEIF 等) を二重回転しない。
            img_array = np.array(vips_image.autorot())
            # 浮動小数点で保存された画像はシーン基準 (1.0 を超える HDR を持ちうる)、整数 (JPEG/PNG/8-16bit TIFF/HEIF 等) は
            # 表示基準 (白 = 1.0)。float32 へ変換する前のデコード結果の dtype で決める。
            source_is_float = img_array.dtype.kind == 'f'
            perf_trace.event("rgb_load.vips_decoded", shape=list(img_array.shape))
            if img_array.ndim == 3 and img_array.shape[2] > 3:
                img_array = img_array[:, :, :3]

            # float32へ
            img_array = core.convert_to_float32(img_array)

            # グレイ画像をカラーへ
            if img_array.ndim == 2 or img_array.shape[2] == 1:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

            # 色空間変更 (埋め込み ICC の TRC でデコードし、リニア ProPhoto RGB へ)
            try:
                icc_data = vips_image.get("icc-profile-data") if vips_image.get_typeof("icc-profile-data") != 0 else None
            except Exception:
                icc_data = None

            def get_icc_profile_name(icc_data):
                if icc_data is None:
                    return "sRGB"
                try:
                    # Pillowでパース
                    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_data))
                    profile_name = ImageCms.getProfileDescription(profile)
                    return profile_name.strip()
                except Exception:
                    return "sRGB"

            src_icc_profile_name = get_icc_profile_name(icc_data)
            img_array = icc_profile.rgb_to_prophoto_linear(img_array, icc_data, src_icc_profile_name,
                                                           core.ICC_PROFILE_TO_COLOR_SPACE, config.get_config('cat'),
                                                           colour_functions)
            img_array = colour_functions.apply_RGB_gamut_mapping(img_array).astype(np.float32)

            # 画像からホワイトバランスパラメータ取得
            params.set_temperature_to_param(param, *core.invert_RGB2TempTint((1.0, 1.0, 1.0)))
            
            # exif のサイズは回転後の実寸に合わせ、Orientation は適用済みなので削除する
            height, width = img_array.shape[:2]
            core.set_exif_image_size(exif_data, 0, 0, width, height)
            exif_data.pop("Orientation", None)

            # 自動露出調整値を適当に設定する
            param['rgb_or_raw'] = 'rgb'
            param['auto_exposure'] = -2.5
            param['scene_referred'] = bool(source_is_float)

            # 情報の設定
            params.set_image_param(param, img_array)
            param['lens_modifier'] = False
            # RAW 側 _load_raw_process と同様、以降の on_fcs / レーティング追読用に param に載せる
            param['exif_data'] = exif_data

            # 正方形へ変換
            #img_array = core.adjust_shape_to_square(img_array)
            
        self.img = np.array(img_array)
        self.fidelity = ImageFidelity.FULL
        perf_trace.event("rgb_load.done")

        return (file_path, self, exif_data, param, LoadStage.RGB_DONE)

    def _load_exr(self, raw, file_path, exif_data, param):
        perf_trace.event("exr_load.enter")
        import cores.exr_io as exr_io

        # EXR はリニア。chromaticities からソース色空間を決め、ProPhoto RGB リニアへ変換。
        # HDR(>1) を保持するためガンマ補正/ガマットマッピングはしない。
        img_array, src_space = exr_io.read_exr_linear(
            file_path, output_colourspace='ProPhoto RGB', cat=config.get_config('cat')
        )
        perf_trace.event("exr_load.decoded", shape=list(img_array.shape), src=src_space)
        logging.info(f"EXR loaded: {file_path} src_colourspace={src_space} shape={img_array.shape} "
                     f"range=[{img_array.min():.4f}, {img_array.max():.4f}]")

        img_array = np.ascontiguousarray(img_array, dtype=np.float32)

        # 画像からホワイトバランスパラメータ取得（RGB 同様ニュートラル）
        params.set_temperature_to_param(param, *core.invert_RGB2TempTint((1.0, 1.0, 1.0)))

        # クロップとexifデータの回転（EXR は通常 Orientation 無し）
        self._delete_exif_orientation(exif_data)

        # 自動露出調整値を適当に設定する
        param['rgb_or_raw'] = 'rgb'
        param['auto_exposure'] = -2.5
        # EXR はシーンリニアの浮動小数点なので出力段のハイライト肩の対象。
        param['scene_referred'] = True

        # 情報の設定
        params.set_image_param(param, img_array)
        param['lens_modifier'] = False
        param['exif_data'] = exif_data

        self.img = img_array
        self.fidelity = ImageFidelity.FULL
        perf_trace.event("exr_load.done")

        return (file_path, self, exif_data, param, LoadStage.RGB_DONE)

    class Result():
        def __init__(self, worker, source):
            self.worker = worker
            self.source = source

    def preload(self, file_path, exif_data, param):
        self.file_path = file_path

        if file_path.lower().endswith(define.SUPPORTED_FORMATS_RAW):            
            result = []
            result.append(ImageSet.Result(worker="_load_raw_preview", source=None))
            result.append(ImageSet.Result(worker="_load_raw_full", source=None))

            return result

        elif file_path.lower().endswith(define.SUPPORTED_FORMATS_EXR):
            result = []
            result.append(ImageSet.Result(worker="_load_exr", source=None))
            return result

        elif file_path.lower().endswith(define.SUPPORTED_FORMATS_RGB):
            result = []
            result.append(ImageSet.Result(worker="_load_rgb", source=None))
            return result
            
        logging.warning("file is not supported " + file_path)
        return None

    def load(self, preload_result, file_path, exif_data, param):
        if not isinstance(preload_result, list):
            return
        worker = preload_result[len(preload_result)-1].worker
        # _load_raw_full は別プロセスへ渡すための一時ファイルを作る。ここは self.img をそのまま使うので
        # 作らない (作ると受け取り手が無く、残ってしまう)。
        if worker == "_load_raw_full":
            worker = "_load_raw_process"
        file_cache_system.run_method(self, worker, config._config, None, file_path, exif_data, param)
