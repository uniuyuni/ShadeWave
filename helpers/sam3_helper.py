"""SAM 3.1 セグメンテーション（MLX バックエンド）。

重みは Hugging Face の `mlx-community/sam3.1-bf16` を使う。公式
`facebook/sam3.1` と違いゲートが無いのでアクセストークン無しで取得できる。
推論は mlx_vlm の SAM 3.1 実装 (`mlx_vlm.models.sam3_1`) を使う。

注意: mlx_vlm 側の `DetectorModel.__call__` は `boxes` を引数に取るものの本体で
使っておらず、bbox（ジオメトリ）プロンプトが機能しない。SAM 3 (v3) 側の実装
`mlx_vlm.models.sam3.sam3.DetectorModel.__call__` には geometry_encoder の出力を
テキストプロンプトへ連結する処理があるので、それを SAM 3.1 の forward へ移植した
ものが `_MlxSam3Backend._forward` にある。これは公式 PyTorch 実装の
`SAM3Image._encode_prompt`（テキスト特徴とジオメトリ特徴を concat）と同じ構成で、
bbox のみ指定時にダミーテキスト "visual" を使う点も公式
`Sam3Processor.add_geometric_prompt` に合わせてある。

mlx_vlm の内部 API に直接触れているため、requirements.txt ではバージョンを固定
している。更新するときは上記 2 つの forward を読み直すこと。
"""

import gc
import logging
import time
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

RESIZE_FACTOR = 1.0

# 公式 Sam3Processor のデフォルトと同じ
CONFIDENCE_THRESHOLD = 0.5

# 公式 Sam3Processor.add_geometric_prompt がテキスト無しのときに使うダミープロンプト
GEOMETRIC_DUMMY_TEXT = "visual"

MLX_MODEL_ID = "mlx-community/sam3.1-bf16"
LOCAL_MODEL_DIR = "checkpoints/sam3.1-mlx"

__model = None
__model_lock = RLock()

_logger = logging.getLogger(__name__)


def _elapsed_ms(start):
    return (time.perf_counter() - start) * 1000.0


def _empty_mlx_cache():
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        _logger.exception("MLX cache release failed")


def release_sam3_model():
    global __model
    with __model_lock:
        released = __model is not None
        __model = None
    gc.collect()
    _empty_mlx_cache()
    if released:
        _logger.info("SAM3 model released")
    return {"sam3_model_released": int(released)}


def _resolve_model_path() -> Path:
    """setup.sh が checkpoints/ へ配置した重みを優先し、無ければ HF キャッシュを見る。
    mlx_vlm.load_model は Path を要求する（内部で `/` 連結する）ので Path で返す。"""
    local = Path(LOCAL_MODEL_DIR)
    if (local / "model.safetensors").is_file():
        return local
    from mlx_vlm.utils import get_model_path

    return Path(get_model_path(MLX_MODEL_ID))


def _attach_local_tokenizer(processor, model_path: Path):
    """mlx_vlm の Sam3Processor は CLIP トークナイザを毎回 Hugging Face から
    取りに行くので、オフライン環境や配布 .app では失敗する。setup.sh が重みと
    同じディレクトリへ保存した実体があればそちらを使う。"""
    if not (model_path / "tokenizer_config.json").is_file():
        _logger.warning(
            "SAM3: ローカルの CLIP トークナイザが見つかりません (%s)。"
            "Hugging Face から取得を試みます（オフラインでは失敗します）。",
            model_path,
        )
        return
    from transformers import CLIPTokenizer

    processor._tokenizer = CLIPTokenizer.from_pretrained(str(model_path))


def _to_uint8_rgb(image):
    """アプリ側は float32 RGB [0,1] を渡してくる。mlx_vlm の前処理は ndarray を
    `astype(np.uint8)` するだけなので、ここで uint8 に揃える。公式 PyTorch 側の
    `v2.ToDtype(torch.uint8, scale=True)` と同じ扱い。"""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        out = arr
    else:
        out = (np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    if out.ndim == 2:
        out = np.stack([out] * 3, axis=-1)
    elif out.shape[2] > 3:
        out = out[:, :, :3]
    return np.ascontiguousarray(out)


class _MlxSam3Backend:
    """mlx_vlm の SAM 3.1 モデルを set_image / prompt の 2 段構成で使うラッパ。"""

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self._text_cache = {}

    # --- 画像側（同じ画像に対する複数プロンプトで使い回す） ---
    def set_image(self, image):
        import mlx.core as mx

        det = self.model.detector_model
        pixel_values = mx.array(
            self.processor.preprocess_image(_to_uint8_rgb(image))["pixel_values"]
        )
        det_features, _, _ = det.vision_encoder(
            pixel_values, need_det=True, need_interactive=False, need_propagation=False
        )
        encoder_feat = det_features[-1]
        encoder_pos = det._pos_enc(encoder_feat)

        b, h, w, d = encoder_feat.shape
        src = encoder_feat.reshape(b, h * w, d)
        pos_flat = encoder_pos.reshape(b, h * w, d)
        mx.eval(src, pos_flat, *det_features)
        return {
            "det_features": det_features,
            "encoder_feat": encoder_feat,
            "encoder_pos": encoder_pos,
            "src": src,
            "pos_flat": pos_flat,
            "spatial": (h, w),
        }

    # --- プロンプト側 ---
    def predict_bbox(self, features, norm_box_cxcywh):
        import mlx.core as mx

        boxes = mx.array(np.asarray(norm_box_cxcywh, dtype=np.float32).reshape(1, 1, 4))
        return self._forward(features, GEOMETRIC_DUMMY_TEXT, boxes)

    def predict_text(self, features, text):
        return self._forward(features, text, None)

    def _text_prompt(self, text):
        if text not in self._text_cache:
            import mlx.core as mx

            encoded = self.processor.preprocess_text(text)
            self._text_cache[text] = self.model.get_input_embeddings(
                mx.array(encoded["input_ids"]), mx.array(encoded["attention_mask"])
            )
        return self._text_cache[text]

    def _forward(self, features, text, boxes_cxcywh):
        """DETR encoder → decoder → mask decoder。`boxes_cxcywh` があるときは
        geometry_encoder の出力をプロンプトへ連結する。"""
        import mlx.core as mx

        det = self.model.detector_model
        inputs_embeds, attention_mask = self._text_prompt(text)

        prompt = inputs_embeds
        prompt_mask = attention_mask

        if boxes_cxcywh is not None and boxes_cxcywh.shape[1] > 0:
            n_boxes = boxes_cxcywh.shape[1]
            box_labels = mx.ones((boxes_cxcywh.shape[0], n_boxes), dtype=mx.int32)
            box_mask = mx.ones((boxes_cxcywh.shape[0], n_boxes), dtype=mx.bool_)
            geom_feats, geom_mask = det.geometry_encoder(
                boxes_cxcywh,
                box_labels,
                box_mask,
                features["encoder_feat"],
                features["encoder_pos"],
            )
            prompt = mx.concatenate([prompt, geom_feats], axis=1)
            if prompt_mask is None:
                prompt_mask = mx.ones(
                    (prompt.shape[0], inputs_embeds.shape[1]), dtype=geom_mask.dtype
                )
            prompt_mask = mx.concatenate(
                [prompt_mask.astype(geom_mask.dtype), geom_mask], axis=1
            )

        encoded = det.detr_encoder(
            features["src"], features["pos_flat"], prompt, prompt_mask
        )
        hs, ref_boxes, presence_logits = det.detr_decoder(
            vision_features=encoded,
            inputs_embeds=prompt,
            vision_pos_encoding=features["pos_flat"],
            text_mask=prompt_mask,
            spatial_shape=features["spatial"],
        )

        pred_logits = det.dot_product_scoring(hs, prompt, prompt_mask)[-1].squeeze(-1)
        presence = presence_logits[-1]
        seg_out = det.mask_decoder(
            hs[-1],
            list(features["det_features"]),
            encoder_hidden_states=encoded,
            prompt_features=prompt,
            prompt_mask=prompt_mask,
        )
        pred_masks = seg_out["pred_masks"]

        scores = mx.sigmoid(pred_logits[0].squeeze()) * mx.sigmoid(presence[0])
        mx.eval(scores, pred_masks)

        scores = np.array(scores).reshape(-1)
        keep = scores > CONFIDENCE_THRESHOLD
        if not keep.any():
            return np.zeros((0,) + tuple(pred_masks.shape[2:]), dtype=np.float32)
        return np.array(pred_masks[0])[keep]


def setup_sam3(device="cpu"):
    """MLX はユニファイドメモリ上の GPU 実行固定なので `device` は使わない
    （PyTorch 版と同じ呼び出し口を保つため引数だけ残している）。"""
    global __model
    with __model_lock:
        if __model is None:
            from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
            from mlx_vlm.utils import load_model

            start = time.perf_counter()
            model_path = _resolve_model_path()
            processor = Sam31Processor.from_pretrained(str(model_path))
            _attach_local_tokenizer(processor, model_path)
            __model = _MlxSam3Backend(load_model(model_path), processor)
            _logger.info(
                "SAM3 ready: mlx path=%s elapsed=%.1fms (requested device=%s は MLX では未使用)",
                model_path,
                _elapsed_ms(start),
                device,
            )
        backend = __model

    return {
        "backend": backend,
        "image": None,
        "image_key": None,
        "features": None,
    }


def _clip_bbox_xywh_int(bbox, img_w, img_h):
    x, y, w, h = [float(v) for v in bbox]
    x0 = int(np.floor(min(x, x + w)))
    y0 = int(np.floor(min(y, y + h)))
    x1 = int(np.ceil(max(x, x + w)))
    y1 = int(np.ceil(max(y, y + h)))
    x0 = min(max(x0, 0), img_w)
    y0 = min(max(y0, 0), img_h)
    x1 = min(max(x1, 0), img_w)
    y1 = min(max(y1, 0), img_h)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def _materialize_mask(mask_logits, org_w, org_h):
    """マスクロジットを元画像サイズへ bilinear 補間してから sigmoid > 0.5 で
    二値化する。公式 PyTorch 版の `state["masks"]` と同じ内容になる
    （sigmoid(x) > 0.5 は x > 0 と等価）。"""
    resized = cv2.resize(
        np.asarray(mask_logits, dtype=np.float32),
        (org_w, org_h),
        interpolation=cv2.INTER_LINEAR,
    )
    return (resized > 0.0).astype(np.float32)


def _select_bbox_mask_candidate(mask_logits, bbox, org_w, org_h):
    x, y, w, h = _clip_bbox_xywh_int(bbox, org_w, org_h)
    bbox_area = max(0, int(w * h))
    best = None
    best_score = None
    best_index = None
    scores = []
    for index, logits in enumerate(mask_logits):
        start = time.perf_counter()
        mask = _materialize_mask(logits, org_w, org_h)
        materialize_elapsed = _elapsed_ms(start)
        total = int(np.count_nonzero(mask > 0.001))
        inside = int(np.count_nonzero(mask[y:y + h, x:x + w] > 0.001)) if w > 0 and h > 0 else 0
        outside = max(0, total - inside)
        max_value = float(np.nanmax(mask)) if mask.size else 0.0
        coverage = inside / bbox_area if bbox_area > 0 else 0.0
        precision = inside / total if total > 0 else 0.0
        dice = (2.0 * inside / (total + bbox_area)) if total > 0 and bbox_area > 0 else 0.0
        score = (dice, coverage, precision, -outside, max_value)
        scores.append((index, inside, outside, coverage, precision, dice, max_value, materialize_elapsed))
        if best_score is None or score > best_score:
            best_score = score
            best_index = index
            best = mask
    _logger.info(
        "SAM3 bbox mask candidates count=%d selected_index=%s bbox=%s selected_score=%s scores=%s",
        len(mask_logits),
        best_index,
        [x, y, w, h],
        best_score,
        scores,
    )
    return best if best is not None else np.zeros((org_h, org_w), dtype=np.float32)


def _set_image(sam3_dict, image, cache_key):
    org_h, org_w = image.shape[0:2]
    start = time.perf_counter()
    resized = cv2.resize(image, (int(org_w * RESIZE_FACTOR), int(org_h * RESIZE_FACTOR)))
    resize_elapsed = _elapsed_ms(start)

    start = time.perf_counter()
    sam3_dict["features"] = sam3_dict["backend"].set_image(resized)
    sam3_dict["image"] = image
    sam3_dict["image_key"] = cache_key
    _logger.info(
        "SAM3 set_image elapsed=%.1fms resize_elapsed=%.1fms image_shape=%s",
        _elapsed_ms(start),
        resize_elapsed,
        resized.shape[:2],
    )


def predict_sam3_for_bbox(sam3_dict, image, bbox, image_key=None):
    org_h, org_w = image.shape[0:2]
    cache_key = image_key if image_key is not None else ("object", id(image))

    if sam3_dict.get("image_key") != cache_key:
        _set_image(sam3_dict, image, cache_key)
    else:
        _logger.info(
            "SAM3 set_image skipped cache_key=%s image_shape=%s", cache_key, image.shape[:2]
        )

    start = time.perf_counter()
    x, y, w, h = [float(v) for v in bbox]
    norm_box_cxcywh = [
        (x + w / 2.0) / org_w,
        (y + h / 2.0) / org_h,
        w / org_w,
        h / org_h,
    ]
    _logger.info(
        "SAM3 bbox normalize elapsed=%.1fms norm_box=%s", _elapsed_ms(start), norm_box_cxcywh
    )

    start = time.perf_counter()
    mask_logits = sam3_dict["backend"].predict_bbox(sam3_dict["features"], norm_box_cxcywh)
    _logger.info(
        "SAM3 add_geometric_prompt elapsed=%.1fms masks=%d",
        _elapsed_ms(start),
        len(mask_logits),
    )
    if len(mask_logits) == 0:
        return np.zeros((org_h, org_w), dtype=np.float32)

    start = time.perf_counter()
    mask = _select_bbox_mask_candidate(mask_logits, bbox, org_w, org_h)
    _logger.info(
        "SAM3 mask materialize elapsed=%.1fms output_shape=%s", _elapsed_ms(start), mask.shape
    )
    return mask


def predict_sam3_for_text(sam3_dict, image, text):
    org_h, org_w = image.shape[0:2]

    if sam3_dict.get("image") is not image:
        _set_image(sam3_dict, image, ("text", id(image)))

    mask_logits = sam3_dict["backend"].predict_text(sam3_dict["features"], text)
    if len(mask_logits) == 0:
        return np.zeros((org_h, org_w), dtype=np.float32)

    return _materialize_mask(mask_logits[0], org_w, org_h)
