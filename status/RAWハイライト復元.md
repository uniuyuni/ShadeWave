# RAWハイライト復元

**このステータスは libraw_enhanced へ移管した（2026-12-02）。以後はこちらを読んで更新しない。**

- 正本：`~/PythonProjects/ShadeWave/external/libraw_enhanced/status/RAWハイライト復元.md`（独立 Git、ブランチ `claude/project-thread-88mmiy`）
- 旧「現在の到達点」節：`external/libraw_enhanced/docs/highlight-recovery/経過記録_2026-11.md`
- 記録・研究コード・テスト・試作の新しい場所：`external/libraw_enhanced/docs/highlight-recovery/MIGRATION_MANIFEST.md`
- データ（太陽③正本など）：`~/ResearchData/libraw_enhanced/highlight-recovery/`（`external/libraw_enhanced/docs/highlight-recovery/DATA_MANIFEST.md`）
- 移管前のこのファイルの原本：`~/ResearchData/libraw_enhanced/highlight-recovery/archive/ShadeWave-status-2026-12-02/RAWハイライト復元.md`

ShadeWave 側の `docs/`・`scripts/`・`tests/`・`tests/results/`・`cores/sensor_evidence.py` は元のまま残してある（コピーで移管）。研究ツールのうち ShadeWave 本体やそのデータを使うものは、libraw_enhanced 側で `SHADEWAVE_ROOT=~/PythonProjects/ShadeWave` を付けて動かす。

再開名は従来どおり `RAWハイライト復元`。作業場所は `external/libraw_enhanced`。
