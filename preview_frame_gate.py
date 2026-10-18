"""プレビューフレームの表示可否判定(Kivy 非依存)。

スライダードラッグ中は 1 フレームの処理中に必ず次の描画要求(version 増加)が来るため、
「現在 version より古いフレームは常に破棄」だとドラッグ中の表示が止まる。この破棄は
表示領域が変わった時のズレ(Mask2 ジオメトリ同期)を防ぐためのものなので、
フレームの「見え方」が現在と同じなら古い version でも表示してよい、という判定をここに集約する。

また half-res プレビュー(ドラッグ中の lv1-lv2 半解像度)を処理時間で自動判定する
DragHalfResGovernor もここに置く。
"""
import dataclasses
import os


def show_stale_param_frames_enabled():
    # キルスイッチ。0/false で旧挙動(古いフレームは常に破棄)。
    value = os.getenv("PLATYPUS_PREVIEW_SHOW_STALE_PARAM_FRAMES", "1")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def debug_enabled():
    return os.getenv("PLATYPUS_DEBUG_PREVIEW_GATE", "0").strip().lower() in {"1", "true", "yes", "on"}


def _close(a, b, eps):
    try:
        return abs(float(a) - float(b)) <= eps
    except (TypeError, ValueError):
        return a == b


def _tuple_close(a, b, eps):
    if a is None or b is None:
        return a is None and b is None
    if len(a) != len(b):
        return False
    return all(_close(x, y, eps) for x, y in zip(a, b))


@dataclasses.dataclass(frozen=True)
class PreviewViewKey:
    """フレームの「見え方」を決める状態のスナップショット。
    これが一致する限り、古い version のフレームを表示してもズーム/マスク/枠はずれない。"""
    imgset_id: int            # id(self.imgset)  (ファイル切替/ロード段階の imgset 差し替えを検出)
    file_path: object         # imgset.file_path
    current_tab: str
    crop_view_key: object     # self.crop_image_view_key
    is_zoomed: bool
    zoom_ratio: float
    click: tuple              # (click_x, click_y)
    texture_size: tuple       # config.get_preview_texture_size()
    mask1_full_preview: bool  # self._mask1_full_preview_backup is not None
    mask2_on: bool
    view_epoch: int           # 表示領域を変える描画要求の通番
    disp_info: tuple = None   # params.get_disp_info(primary_param) を tuple(float) 化したもの

    def same_view(self, other, eps=1e-6):
        if other is None:
            return False
        if self.disp_info is None or other.disp_info is None:
            if not (self.disp_info is None and other.disp_info is None):
                return False
        elif not _tuple_close(self.disp_info, other.disp_info, eps):
            return False
        if not _close(self.zoom_ratio, other.zoom_ratio, eps):
            return False
        if not _tuple_close(tuple(self.click), tuple(other.click), eps):
            return False
        return (
            self.imgset_id == other.imgset_id
            and self.file_path == other.file_path
            and self.current_tab == other.current_tab
            and self.crop_view_key == other.crop_view_key
            and self.is_zoomed == other.is_zoomed
            and tuple(self.texture_size) == tuple(other.texture_size)
            and self.mask1_full_preview == other.mask1_full_preview
            and self.mask2_on == other.mask2_on
            and self.view_epoch == other.view_epoch
        )


def frame_view_key(start, end):
    """フレーム開始時(パイプライン前)と終了時(パイプライン後)のキーから、そのフレームの見え方キーを返す。
    パイプライン自身は disp_info を更新しうる(クロップ反映など)ので disp_info は end を採用する。
    disp_info 以外のフィールド(UI スレッドだけが変える)がフレーム中に変わっていたら、そのフレームは
    どちらの見え方で計算されたか保証できないので None(=古いフレームとしては表示不可)を返す。"""
    if start is None or end is None:
        return None
    if dataclasses.replace(start, disp_info=end.disp_info).same_view(end):
        return end
    return None


@dataclasses.dataclass(frozen=True)
class GateDecision:
    display: bool
    reason: str   # "latest" / "legacy_allow_stale" / "stale_same_view" / "stale_view_changed" / "stale_disabled" / "older_than_displayed"


def decide_display(frame_version, current_version, last_displayed_version, legacy_allow_stale,
                   frame_view, current_view, show_stale_param_frames=None):
    """フレームを表示してよいか判定する。

    優先順:
    1. 既に表示済みの version より古いフレームは常に破棄(older_than_displayed)
    2. 最新フレームは表示(latest)
    3. 既存の allow_stale 経路は表示(legacy_allow_stale。追加チェックは呼び出し側)
    4. キルスイッチ無効なら破棄(stale_disabled)
    5. 表示領域が同じなら古いフレームも表示(stale_same_view)
    6. それ以外は破棄(stale_view_changed)
    """
    if (frame_version is not None and last_displayed_version is not None
            and frame_version < last_displayed_version):
        return GateDecision(False, "older_than_displayed")
    if frame_version is None or frame_version >= current_version:
        return GateDecision(True, "latest")
    if legacy_allow_stale:
        return GateDecision(True, "legacy_allow_stale")
    if show_stale_param_frames is None:
        show_stale_param_frames = show_stale_param_frames_enabled()
    if not show_stale_param_frames:
        return GateDecision(False, "stale_disabled")
    if frame_view is not None and current_view is not None and frame_view.same_view(current_view):
        return GateDecision(True, "stale_same_view")
    return GateDecision(False, "stale_view_changed")


DEFAULT_DRAG_HALF_RES_BUDGET_MS = 33.0


def drag_half_res_budget_ms():
    # フル解像度のドラッグフレームがこの時間(ms)を超えたら、そのドラッグの残りを half-res にする。
    # 0 以下なら旧挙動(ドラッグ中は常に half-res)。不正値は既定値。
    value = os.getenv("PLATYPUS_DRAG_HALF_RES_BUDGET_MS")
    if value is None:
        return DEFAULT_DRAG_HALF_RES_BUDGET_MS
    try:
        return float(str(value).strip())
    except ValueError:
        return DEFAULT_DRAG_HALF_RES_BUDGET_MS


class DragHalfResGovernor:
    """スライダードラッグ1回ごとに half-res を使うか決める。
    - 軽いスライダー(後段の効果だけ再計算されるもの)は full のまま: half-res の切替時は lv1-lv2 全再計算
      (pipeline2 の lv1reset)になり、開始時とリリース時にかえって重くなるため。
    - 一度 half-res に入ったらそのドラッグ中は戻さない(切替のたびに全再計算が走るのを防ぐ)。
    スレッド: begin/end は UI スレッド、should_use_half_res/observe は描画スレッドから呼ばれる。
    bool の単純代入だけなので GIL 下で整合性は保たれる。"""

    def __init__(self, budget_ms_getter=None):
        self._budget = budget_ms_getter or drag_half_res_budget_ms
        self._engaged = False

    def begin_drag(self):
        self._engaged = False

    def end_drag(self):
        self._engaged = False

    @property
    def engaged(self):
        return self._engaged

    def should_use_half_res(self, eligible):
        if not eligible:
            return False
        if self._budget() <= 0:
            return True
        return self._engaged

    def observe(self, eligible, used_half_res, frame_ms):
        if eligible and not used_half_res and frame_ms > self._budget():
            self._engaged = True
