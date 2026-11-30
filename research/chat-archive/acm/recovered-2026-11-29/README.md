# ShadeWave 色彩研究引継ぎ
最新の採否判断・次の作業順序: https://github.com/uniuyuni/ShadeWave/blob/main/docs/color-research-handoff.md
このZIPは手元の実験コード、数値結果、初期設計書、UI試作、初期Labを保存する履歴資料です。写真、RAW、補正画像、色辞典、認証情報は含めません。初期設計の採否は最新GitHub引継ぎを優先してください。

最新コード: acm_generalized.py (acm_mixture_candidate.pyに依存)。実験用で本体組込み未実施。Python NumPy / OpenCV / SciPy / Pillow。例: python acm_generalized_test.py (合成432比較および基本テスト)。実写テストは手元の _DSF9281.jpg を使用、一部スクリプトには /mnt/data 固定パスあり。_DSF9353.JPG は未試験。RAWは未検証。各スクリプトは既存成果の保存であり、このアーカイブ作成時に全テストを再実行したわけではありません。
色域制御・通常ACM本体統合を次に進める。混色方式は試験モード、ノイズ付き同色の誤分離と高彩度の補正停止は未解決。既存HSL保持。写真は必要時のみ再添付する。
