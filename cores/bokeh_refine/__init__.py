"""玉ボケ補正（Bokeh Refine）: 玉ボケの年輪・もやもやの除去と縁の計測。

Kivy 非依存の純関数群。入力は float32 ProPhoto リニア（HDR で 1.0 超あり）。
値のクリップやガンマは一切行わない。設計は docs/bokeh-refine-design.md を参照（§11 にこのパッケージの構成）。

  analyze()       段階 A-E, G（検出 -> 幾何 -> 滑らかなモデル -> テンプレート -> 信頼度 -> 縁の計測）
  render()        段階 F（差分の描き直し）。玉ボケの支持域の外は入力とビット単位で一致する
  refine_bokeh()  1 件キャッシュ付きの便利関数（強さだけを動かしたときは render だけ再実行）

調整値は BokehConfig（config.py）に集約している。analyze / get_analysis / refine_bokeh の config 引数で差し替える。
"""
from .cache import clear_cache, image_fingerprint
from .config import DEFAULT_CONFIG, BokehConfig, BokehConfigError
from .debug import DEBUG_DIR_ENV, dump_debug
from .measure import summary_text
from .pipeline import analyze, cached_summary, get_analysis, refine_bokeh
from .render import render
from .template import TEMPLATE_MODELS, TemplateModel
from .types import BokehAnalysis, BokehDisc

__all__ = [
    "analyze", "render", "refine_bokeh", "get_analysis", "clear_cache", "cached_summary", "summary_text",
    "dump_debug", "image_fingerprint", "DEBUG_DIR_ENV",
    "BokehDisc", "BokehAnalysis", "BokehConfig", "BokehConfigError", "DEFAULT_CONFIG", "TemplateModel", "TEMPLATE_MODELS",
]
