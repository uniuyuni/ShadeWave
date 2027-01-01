"""玉ボケ補正（Bokeh Refine）: 玉ボケの中の年輪ボケ・まだら模様を薄くする（採用構成 v23b）。

Kivy 非依存の純関数群。入力は float32 ProPhoto リニア（HDR で 1.0 超あり）。流れは pipeline.py、閾値は config.py。

  analyze()       解析（検出 → 平坦化 → 取り消し → 輪型 → arcband → 筋の保護）。Texture 100 の結果を差分タイルで持つ
  render()        描き直し（Texture 0〜100）。s=0 で入力、s=1 で v23b とビット一致
  refine_bokeh()  キャッシュ付きの便利関数（強さだけを動かしたときは render だけ再実行）。解析はディスクにも残す（cache.py）
"""
from .cache import clear_cache, image_fingerprint
from .config import DEFAULT_CONFIG, BokehConfig
from .pipeline import Analysis, analysis_name, analyze, cached_summary, get_analysis, refine_bokeh, render, summary_text
from .types import BokehDisc

__all__ = [
    "analyze", "render", "refine_bokeh", "get_analysis", "clear_cache", "cached_summary", "summary_text",
    "image_fingerprint", "analysis_name", "Analysis", "BokehDisc", "BokehConfig", "DEFAULT_CONFIG",
]
