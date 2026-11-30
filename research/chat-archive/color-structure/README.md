# 色彩構造・光学的混色補正
正本: [R1–41詳細および追記](../../../docs/color-research-handoff.md)、[R1–56中間報告](../../../docs/color-research-interim-r56.md)、[文献再開資料](../../../docs/color-selection-literature-restart.md)、[3アンカーUI](../../../docs/color-wheel-three-anchor-design.md)。
R47 Hを比較基準。R53 Tは黄葉の限定成功、R56の赤い実・絵馬・落ち葉で固定白色化が一般化失敗。旧Tの白への変位は禁止、探索部品のみ検証候補。R48–49の後処理は主方式不採用。R54–55目視改善未確定。R34タイルbitwise一致は特定条件の報告値。R36モザイク可視化は設計採用で製品未実装。
R57: 線形光 I=aF+(1-a)B、D_mix=a[T_edit(F)-F]、D_H=H(I)-I（対象編集のみ）、I_new=I+D_H+q(D_mix-D_H)。qは信頼度付き境界支持。m/a/q/gを混同しない。多成分、残差、非識別性、反例を保持。これは仮説で実装・検証未実施。比較A/H/旧T/新成分/合成、ゼロexact、L/C/h正負・弱/通常/強、独立画像、背景漏れ、同位置A/B、勾配・色域前後を評価。白以外・暗化でも成立が必要。単一画像に過適合させない。
prototypes/color-structure-v0.1.4.html は旧UI試作（抽出テキスト）。R1–56実験コードとは別物。rounds.json は回収状況であって実験データではない。
