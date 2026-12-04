# R89 混合(ぼけ)エッジ補正 — 評議会 LIGHT(3 ラウンド)

研究のみ。本体は変更していない。写真・RAW・出力画像はリポジトリ外(`/Users/uniuyuni/ResearchData/ShadeWave/runs/r89/`)。

## 推奨(1 段落)

自動で全画像に効かせられる「強くて副作用のない」方式は見つからなかった。黄葉の下端の暗い帯を最もよく消すのは **wgf32s**(補正量 m(T(x)-x) を、局所の明暗の両端の画素だけが投票する重み付きガイデッドフィルタで当て直す方式。r=32、窓の最小・最大は平滑化、ガードなし)。下端プロファイルの暗い帯の深さは .076 → .020、2 色混合の理想値との誤差(RMSE)は .048 → .022 で、下端・左端に盛り上がりはない。ただしシャープな画像では、ユーザーが範囲から外した細い隙間(草の間の空、ガラスの暗い縞)を 0〜12 px にわたって明るくし(L +.03〜.05)、範囲の内側の補正も弱める(平均 -.02〜-.04)。もう一つの **wgfmix32** は、同じ当て直しを「直接補正より弱めない」制約と 2 色混合ゲートで絞った安全版。halo は IMGP1322 .017 / glass .007 まで下がり、範囲内も弱めないが、黄葉の下端の改善は半分(.076 → .044、R67 と同程度で、盛り上がりはない)にとどまる。自動判定でぼけ縁とシャープな除外領域を分ける手がかり(縁の幅、輝度の位置)は検証で否定された。そのため本体候補は「安全版 wgfmix32 を既定にする」か「wgf32s 型をユーザーが強さを決めるスライダーにする」かの二択になり、ユーザー判断が必要。上端のこぶ(現行でも +.07 程度)は別の問題(部分的な m が明度の傾斜に乗る過補正)で、どの候補でも直らない。

## パイプライン(engine.js の Python 移植、common.py)

カメラ WB の ProPhoto リニア、中央値の輝度 .18、長辺 1024。範囲は spot_full(L 重み .25、弱い裾の除去、正規化)→ 色ガイドのガイデッドフィルタ(L,2a,2b、r8、eps 1e-3)。編集 T は露出型の明度(2^1.6 倍、Y .7 より上は肩)= engine.js の applyPointACM(light=1)。表示は R67 radial。評価監査の結果、engine.js との数式差はなし(spot_full は外部関数なので数値照合はしていない。製品経路の lLUT 型の明度は対象外)。

## 候補(candidates.py)

| 名前 | 内容 | 判定 |
|---|---|---|
| current | y = x + m(T(x)-x) | 基準。下端に暗い帯 |
| endpoints | R67 の混合レイヤー(engine.js の mixing) | 前回却下。左端で盛り上がり |
| dgf16/24 | 補正差分 D を線形 RGB ガイドのガイデッドフィルタで当て直す | 平滑にはなるが持ち上げが弱い。glass で halo .07〜.11 |
| lgf16 | log ゲイン場を同じフィルタで当て直す | 理論どおり持ち上げがほぼない(B が F より明るいと過補正の向きになり、クランプで消える) |
| matte24 | 大半径のアルファと滑らかな F で (α-m)(T(F)-F) を足す | glass で halo .14 |
| wgf20/32(k) | 端の画素だけが投票する重み付きフィルタ + 直接結果の min/max ガード | **ガードが四角いブロックの段差を作る**ため不採用 |
| **wgf32s** | wgf32 の min/max を平滑化し、ガードを外す | 黄葉では最良。他画像では除外した隙間を埋める・範囲内を弱める |
| **wgfmix32** | wgf32s に「直接補正より弱めない」+ R67 の a と信頼度をゲートとしてだけ使う(T(F)-F は使わない) | 副作用は小さい。黄葉の持ち上げは半分 |

## 黄葉のプロファイル(5 本の平行線の平均。ideal = 端の色 F,B の 2 色混合で葉の層だけ補正した参照)

プロファイルごとの指標: dip = 端の値より下に沈む深さ(暗い帯)、viol+ = 単調性の破れ(元画像との差)、rmse = ideal との誤差。

| 候補 | bottom dip / viol+ / rmse | left | top |
|---|---|---|---|
| current | .076 / +.022 / .048 | .001 / +.019 / .040 | .002 / -.094 / .052 |
| endpoints | .036 / -.015 / .038 | .001 / +.020 / .029 | .002 / -.094 / .052 |
| dgf24 | .042 / -.025 / .033 | .001 / +.002 / .031 | .003 / -.093 / .053 |
| lgf16 | .076 / +.013 / .045 | .001 / +.014 / .044 | .004 / -.092 / .038 |
| **wgf32s** | **.020** / -.013 / **.022** | .001 / +.003 / .035 | .002 / -.076 / .071 |
| **wgfmix32** | .044 / -.020 / .034 | .001 / +.014 / .037 | .002 / -.094 / .061 |

**bottom** [520, 495]→[520, 612](8 px ごと、OKLab L)

| | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 72 | 80 | 88 | 96 | 104 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m | 0.91 | 0.91 | 0.91 | 0.92 | 0.94 | 0.95 | 0.92 | 0.80 | 0.55 | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| before | 0.56 | 0.56 | 0.57 | 0.57 | 0.58 | 0.59 | 0.59 | 0.60 | 0.60 | 0.67 | 0.77 | 0.89 | 0.77 | 0.82 | 0.84 |
| ideal | 0.80 | 0.80 | 0.80 | 0.80 | 0.81 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.84 | 0.89 | 0.84 | 0.86 | 0.86 |
| current | 0.80 | 0.80 | 0.80 | 0.81 | 0.83 | 0.84 | 0.84 | 0.83 | 0.78 | 0.72 | 0.77 | 0.89 | 0.77 | 0.82 | 0.84 |
| endpoints | 0.80 | 0.80 | 0.80 | 0.81 | 0.83 | 0.85 | 0.85 | 0.86 | 0.85 | 0.77 | 0.78 | 0.89 | 0.78 | 0.82 | 0.84 |
| dgf24 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.83 | 0.83 | 0.82 | 0.78 | 0.76 | 0.79 | 0.89 | 0.79 | 0.82 | 0.84 |
| wgf32s | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.83 | 0.83 | 0.82 | 0.79 | 0.79 | 0.83 | 0.92 | 0.80 | 0.84 | 0.85 |
| wgfmix32 | 0.81 | 0.81 | 0.81 | 0.81 | 0.83 | 0.84 | 0.84 | 0.83 | 0.79 | 0.79 | 0.79 | 0.89 | 0.78 | 0.82 | 0.84 |

**left** [535, 505]→[445, 420](8 px ごと、OKLab L)

| | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 72 | 80 | 88 | 96 | 104 | 112 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m | 0.92 | 0.91 | 0.91 | 0.93 | 0.95 | 0.96 | 0.96 | 0.96 | 0.94 | 0.89 | 0.74 | 0.46 | 0.14 | 0.00 | 0.00 | 0.00 |
| before | 0.57 | 0.56 | 0.56 | 0.57 | 0.57 | 0.58 | 0.59 | 0.59 | 0.58 | 0.59 | 0.59 | 0.55 | 0.48 | 0.42 | 0.40 | 0.39 |
| ideal | 0.81 | 0.80 | 0.80 | 0.81 | 0.81 | 0.81 | 0.82 | 0.82 | 0.81 | 0.82 | 0.82 | 0.77 | 0.62 | 0.48 | 0.40 | 0.40 |
| current | 0.81 | 0.80 | 0.80 | 0.81 | 0.82 | 0.84 | 0.85 | 0.85 | 0.83 | 0.84 | 0.81 | 0.68 | 0.52 | 0.42 | 0.40 | 0.39 |
| endpoints | 0.81 | 0.80 | 0.80 | 0.81 | 0.82 | 0.84 | 0.85 | 0.85 | 0.84 | 0.85 | 0.85 | 0.76 | 0.56 | 0.42 | 0.40 | 0.40 |
| dgf24 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.83 | 0.84 | 0.84 | 0.82 | 0.81 | 0.78 | 0.69 | 0.56 | 0.43 | 0.40 | 0.39 |
| wgf32s | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.83 | 0.84 | 0.84 | 0.82 | 0.81 | 0.78 | 0.68 | 0.55 | 0.43 | 0.40 | 0.39 |
| wgfmix32 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.84 | 0.85 | 0.85 | 0.83 | 0.84 | 0.81 | 0.69 | 0.54 | 0.42 | 0.40 | 0.39 |

**top** [745, 365]→[590, 225](8 px ごと、OKLab L)

| | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 72 | 80 | 88 | 96 | 104 | 112 | 120 | 128 | 136 | 144 | 152 | 160 | 168 | 176 | 184 | 192 | 200 | 208 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.97 | 0.97 | 0.96 | 0.95 | 0.94 | 0.92 | 0.87 | 0.80 | 0.70 | 0.58 | 0.47 | 0.36 | 0.24 | 0.14 | 0.07 | 0.03 | 0.03 | 0.01 | 0.01 | 0.03 | 0.06 |
| before | 0.54 | 0.55 | 0.55 | 0.55 | 0.55 | 0.55 | 0.55 | 0.55 | 0.55 | 0.56 | 0.56 | 0.58 | 0.59 | 0.61 | 0.64 | 0.66 | 0.68 | 0.71 | 0.73 | 0.75 | 0.77 | 0.78 | 0.77 | 0.90 | 0.90 | 0.80 | 0.72 |
| ideal | 0.79 | 0.79 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 | 0.77 | 0.77 | 0.76 | 0.75 | 0.74 | 0.73 | 0.72 | 0.73 | 0.75 | 0.77 | 0.78 | 0.77 | 0.92 | 0.90 | 0.80 | 0.72 |
| current | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.80 | 0.81 | 0.82 | 0.83 | 0.84 | 0.85 | 0.85 | 0.84 | 0.83 | 0.81 | 0.80 | 0.79 | 0.79 | 0.78 | 0.91 | 0.90 | 0.81 | 0.74 |
| endpoints | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.80 | 0.81 | 0.82 | 0.83 | 0.85 | 0.87 | 0.86 | 0.84 | 0.81 | 0.80 | 0.80 | 0.79 | 0.79 | 0.78 | 0.91 | 0.90 | 0.81 | 0.74 |
| dgf24 | 0.78 | 0.78 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.80 | 0.80 | 0.81 | 0.82 | 0.83 | 0.84 | 0.84 | 0.84 | 0.84 | 0.82 | 0.82 | 0.82 | 0.82 | 0.81 | 0.92 | 0.91 | 0.81 | 0.74 |
| wgf32s | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.78 | 0.78 | 0.78 | 0.79 | 0.79 | 0.81 | 0.82 | 0.83 | 0.85 | 0.85 | 0.86 | 0.87 | 0.87 | 0.87 | 0.87 | 0.86 | 0.85 | 0.94 | 0.92 | 0.82 | 0.74 |
| wgfmix32 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.79 | 0.80 | 0.81 | 0.82 | 0.83 | 0.84 | 0.85 | 0.85 | 0.86 | 0.87 | 0.86 | 0.80 | 0.79 | 0.79 | 0.78 | 0.91 | 0.90 | 0.81 | 0.74 |

## 4 画像の盛り上がり・halo(L 単位、同じ +1.6 段、スポイトは user_spots / 既定)

rim/dark = m の勾配方向の 6〜20 px で、周囲より明るい/暗い量から元画像自身の極値を引いたもの(p99)。halo = 範囲外(m<.05)で m>.5 からの距離帯ごとの L_out − L_current の平均(黄葉では本来持ち上げるべき混合画素を含むので参考値)。内側 = m>.5 での L_out − L_current(平均/p01)。時間は numpy、1 枚あたり(秒)。

| 画像 | 候補 | rim p99 | dark p99 | halo 0-4 | 4-12 | 12-24 | 24-48 | 内側 | 時間 |
|---|---|---|---|---|---|---|---|---|---|
| yellow | current | 0.087 | 0.095 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.02 |
| yellow | endpoints | 0.086 | 0.093 | 0.012 | 0.004 | 0.004 | 0.001 | — | 0.53 |
| yellow | dgf24 | 0.040 | 0.040 | 0.021 | 0.019 | 0.021 | 0.011 | — | 0.74 |
| yellow | lgf16 | 0.046 | 0.059 | 0.007 | 0.007 | 0.006 | 0.002 | — | 0.53 |
| yellow | wgf32s | 0.044 | 0.042 | 0.019 | 0.020 | 0.022 | 0.015 | -.009/-.103 | 1.53 |
| yellow | wgfmix32 | 0.086 | 0.090 | 0.003 | 0.003 | 0.002 | 0.000 | +.001/.000 | 2.69 |
| IMGP2139 | current | 0.146 | 0.100 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.04 |
| IMGP2139 | endpoints | 0.129 | 0.089 | 0.056 | 0.017 | 0.005 | 0.002 | — | 2.04 |
| IMGP2139 | dgf24 | 0.114 | 0.079 | 0.025 | 0.010 | 0.007 | 0.005 | — | 1.89 |
| IMGP2139 | lgf16 | 0.142 | 0.100 | 0.012 | 0.003 | 0.002 | 0.001 | — | 1.36 |
| IMGP2139 | wgf32s | 0.110 | 0.072 | 0.044 | 0.031 | 0.016 | 0.014 | -.022/-.089 | 2.57 |
| IMGP2139 | wgfmix32 | 0.120 | 0.087 | 0.028 | 0.011 | 0.002 | 0.000 | +.001/.000 | 3.41 |
| IMGP1322 | current | 0.111 | 0.074 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.05 |
| IMGP1322 | endpoints | 0.090 | 0.073 | 0.009 | 0.004 | 0.001 | 0.000 | — | 1.29 |
| IMGP1322 | dgf24 | 0.079 | 0.053 | 0.005 | 0.006 | 0.006 | 0.003 | — | 1.22 |
| IMGP1322 | lgf16 | 0.080 | 0.050 | -0.004 | 0.000 | 0.002 | 0.001 | — | 1.01 |
| IMGP1322 | wgf32s | 0.071 | 0.047 | 0.053 | 0.041 | 0.026 | 0.010 | -.023/-.065 | 1.03 |
| IMGP1322 | wgfmix32 | 0.104 | 0.070 | 0.017 | 0.005 | 0.001 | 0.000 | +.001/.000 | 2.69 |
| glass | current | 0.109 | 0.163 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.02 |
| glass | endpoints | 0.110 | 0.144 | 0.026 | 0.010 | 0.006 | 0.001 | — | 0.51 |
| glass | dgf24 | 0.071 | 0.029 | 0.106 | 0.073 | 0.012 | 0.009 | — | 0.73 |
| glass | lgf16 | 0.074 | 0.124 | 0.019 | 0.014 | 0.004 | 0.002 | — | 0.53 |
| glass | wgf32s | 0.061 | 0.071 | 0.027 | 0.029 | 0.014 | 0.013 | -.043/-.172 | 0.74 |
| glass | wgfmix32 | 0.109 | 0.156 | 0.007 | 0.004 | 0.002 | 0.000 | +.008/.000 | 1.23 |

## 評議会の経過

- 開催理由: ユーザーの依頼。方式の探索を、理論・検証・評価の独立した見方で行うため。
- R1: 理論・文献役(Fable)は、K1(差分のガイデッドフィルタ)は「足さずに再配分するだけ」で、ぼけ幅が r に近づくと持ち上げが半分以下になると玩具モデルで示した。その代わりに、端の画素だけが投票する重み付きフィルタ(wgf)を提案。評価監査役(Sonnet)は移植の一致を確認し、指標の盲点(15 px 窓では部分範囲の縁の明るい帯を見逃す、暗い帯の指標がない、0〜24 px の halo が混合画素と混ざる)を指摘。これを受けて指標を差し替えた(法線方向の rim/dark、単調性の破れ、2 色混合の理想値、距離帯ごとの halo)。
- R2: 検証・反論役(Opus)は、他画像の halo が反エイリアスではなく、除外した 6〜14 px の隙間の塗りつぶしであること(+.12〜.16 L)と、範囲の内側の補正が弱まることを示した。縁の幅や輝度位置によるゲートでは画像を分けられないことも確認。リード(Opus)はガードによるブロック段差を発見して外した(wgf32s)。
- R3: リードが wgfmix32(弱めない制約 + 2 色混合ゲート)を試験。副作用は消えたが、黄葉の持ち上げは半分になった。3 ラウンドで収束(トレードオフは確定)したため、ユーザーに判断を仰ぐ。
- 実行モデル: Opus(リード、検証・反論役)、Fable(理論・文献役)、Sonnet(評価監査役)。

## 未解決・未確認

- ぼけた混合縁と、シャープで質感のある除外領域を自動で分ける手がかりは見つかっていない(幅、輝度位置、R67 の残差ゲートはいずれも不十分か副作用あり)。
- 上端のこぶ: 部分的な m(.9→.1)が明度の傾斜(.58→.76)に乗るため、現行でも中間が .85 まで過補正になる(理想は .71〜.78)。混合縁とは逆向きの補正が必要で、未着手。
- 2 色混合の理想値は黄葉 1 枚の 3 本の線だけで確認。他の 7 枚、別の編集(色相・彩度、暗くする方向)、製品の lLUT 型の明度では未確認。
- ブラウザでの所要時間は未計測。wgf は既存のガイデッドフィルタの約 4 倍の箱フィルタ + 最小・最大フィルタで、numpy では 1〜3 秒(現行 0.02 秒。現行のガイデッドフィルタ自体は rng 側で別に計算済み)。
- 表示画像の自然さは、縮小した切り抜きでのみ確認(等倍の全体は未確認)。

## 再現

```
python -m research.color_range.rounds.r89.run      # runs/r89/results.json, *.jpg
python -m research.color_range.rounds.r89.summary  # 表
```

## R89b 追加分析(ユーザー: 全部強い版が良いが違和感がある。明るさ変化の決め方が原因かもしれない)

各画素が何段明るくなったか(log2(Y_out/Y_in))の地図で確認した。強い版の違和感は「明るさの変化を足し算の量として近所で当て直す」ことから来ている。

- ① 範囲の内側で段数が下がり、ムラになる。範囲内(m>.9)の平均: glass 1.29 → 0.99 段(77% の画素が本来の 80% 未満)、IMGP1322 1.53 → 1.38、IMGP2139 1.07 → 0.97、yellow 1.55 → 1.52。明るい画素ほど弱まる(glass で Y>.3 の画素は 72%、IMGP2139 は 87%)。肩のかかる明るい画素は倍率が小さく、足し算の量のアフィン当てはめでは表しきれないため。
- ② 範囲の外 0〜12 px が 0.03 → 0.17〜0.29 段(p99 0.6〜1.1 段)明るくなる。glass では映り込みや暗い縞まで霞む。
- 対策: ①は「範囲内は現行の補正より弱めない」(wgf32n)で直る。内側の段数は現行と同じに戻り、黄葉の下端の暗い帯は .020 のまま。ただし左端の改善は小さくなり(over .041)、黄葉の rim p99 は .080。②は残る(ゲートで止めると改善が半分になる。R3 の wgfmix32)。
- 地図: 比較ページの追加節、runs/r89/diag/。

## R89c 露出倍数で当て直す案(ユーザーの質問)

wgf32s の当て直し対象を、足し算の量から段数(m×本来の段数)に変えた版。黄葉の下端の暗い帯 .050、範囲外 0〜12 px 0.09〜0.12 段、範囲内の段数 glass 0.93 / IMGP1322 1.27 / IMGP2139 0.88 / 黄葉 1.49。にじみは減ったが、縁の持ち上げは半分になり、内側はさらに弱まった。縁の画素に正しい倍率 1+α(g−1)F/x は色に対して曲がった形なので、一次式の当てはめでは表せない。

## R89d 評議会: 縁だけに上乗せする範囲の決め方(LIGHT, 2 ラウンドで収束)

合格基準(stops_eval.py): 黄葉の下端の暗い帯 ≤ .03 かつ RMSE ≤ .028、範囲内の段数の変化 ±.02 以内、シャープな 3 画像の範囲外 0〜12 px で平均 ≤ .05 段かつ p99 ≤ .25 段。

- 実験・反論役(Opus): 画素ごとの手がかり(きれいな F/B 場から求めた混合率、OKLab での混合率、侵食+再構成、高周波の割合、等距離平均)7 案は、どれも暗い帯 .04 より下げられないか、にじみが残る。黄葉で持ち上げが要る画素(m=0、a≈.18、地面の模様の上)は、シャープな画像で除外された隙間と画素単位では区別できない。目視でも、切り抜いたような輪郭やブロック状の段差が出た。
- 理論役(Fable): 暗い帯を「補正後に、もともと暗かった範囲内の画素より縁の方が暗くなる」明暗の逆転として捉え、その逆転分だけを上乗せする(isov)。R2 で、低域の log 明るさで不足分を測り、滑らかな段数の場として掛ける版に改良(isos、edge_order.py)。
- リードの目視: isov は黄葉の下の地面の質感を潰す(平らなベージュ+暗い点)。isos で解消(高域の質感の比 .93、現行 .94、wgf32n .85)。ガラスの白飛びもない。

| 候補 | 下端 dip / rmse | 左端 rmse | 範囲内 Δ段 | 範囲外 0–12 px 平均/p99(2139・glass・1322) | 時間 |
|---|---|---|---|---|---|
| 現行 | .076 / .048 | .040 | 0 | .031/.131・.018/.133・.035/.134 | 0.02 s |
| wgf32n | .020 / .025 | .034 | ≤.003 | .258/.681・.280/1.09・.291/.626 | 1.3 s |
| **isos** | .028 / .030 | .040 | ≤.001 | .032/.133・.023/.178・**.152/.504** | 2.5–3.1 s |

判定: isos は IMGP2139 と glass では合格。黄葉は暗い帯の基準は満たすが、RMSE は基準に .002 届かない。IMGP1322 は不合格。ただし IMGP1322 の範囲外の画素の 84% は、現行の補正自体が空と草の明暗を逆転させている場所で、isos はその逆転を戻している。これを「にじみ」とみなすかは見た目で判断が必要(ユーザー判断)。左端は改善しない。

未確認: 暗くする方向の補正、+1.6 段以外の強さ、残り 7 枚の画像、ブラウザでの処理時間(numpy で現行の約 100 倍)。

## R89e 上端の暗い輪っか(ユーザーが等倍で確認)

- 原因: 上端の葉は色相が少しずれていて、m が .05〜.3 しかない。入力の明るさは葉の内側とほぼ同じ(L .57〜.58)。現行では、内側(L .78)と外側(.64〜.81)の両方が明るくなるのに、そこだけ .615 に残って輪になる。混ざった縁の問題ではなく、範囲の問題(部分的な m)。
- isos は「入力が δ=0.4 段以上暗かった範囲内の画素より暗くならない」という条件なので、同じ明るさの葉は救えない(.632 まで)。さらに wgf32n による上限(mix='min')も効いている。
- isos(δ=.1, mix=None): 輪の部分が .74〜.77 になり、ほぼ消える。黄葉の下端の暗い帯は .034。代わりに範囲外 0〜12 px のにじみが増える: 平均/p99 で IMGP2139 .049/.415、glass .029/.493、IMGP1322 .223/.681 段。glass の縞の切り抜きでは目立つ変化はない。δ=0 もほぼ同じ。

## R90 評議会: 黄葉の上縁の暗い輪っか(LIGHT, 2 ラウンド)

推奨: 輪は縁のルールの閾値・条件では直せない(範囲の問題)。範囲側の修正「局所の色相中心」(local_seed.py、lseed)を isos と組み合わせるのが現時点の最良。輪の画素の平均 L は .631 → .759(隣の内側 .785)。シャープな 3 画像の範囲外のにじみは、isos 単独とほぼ同じ(IMGP2139 p99 .24 は基準 .25 の近く、IMGP1322 は isos 由来で .152)。ただし、輪の最も暗い 10%(p10 .62)は残り、黄葉の範囲内の段数は +.026 変わる(部分的に入っていた葉が持ち上がるため。基準 .02 を少し超える)。lseed は「色相の中心が近くに合わせて ±15° まで動く」もので、連結した面への伝播(R82)とは別物だが、考え方は近い。却下済みの系統と見なすかはユーザーの判断。

- 照合: クラウドの JS 版 applyIsos(pq2tox 74a1f05、マージ済み)は edge_order.isos と一致。輪の画素全体(m .05–.3、L_in .55–.60、x480–900、y150–330、n=1491)で、isos δ.1 の平均は .694(JS .695)。以前報告した .74–.77 は 1 本のプロファイル上の狭い区間の値だった。
- 検証役(Opus): 輪は葉の上縁 x 640–1024、y ≈190–290、幅 30–60 px、深さ最大 .19 L、平均 m .17。現行にもある。isos の閾値などを変えた版は、どれも平均 .69–.71、p10 .61–.62 で止まる。2 点目のスポイトを (700,214) に置くと .775 になり、範囲内は不変。しかし背景の葉にも m .2–.5 がかかり(m2>.5 が葉の外に 5922 px)、範囲どうしの境目に細い暗い線が出る。(760,205) に置くと背景の 31% を取り込む。
- 理論役(Fable): l_out = l_in + log2(1+m(g−1))。m が l_in より先に下がると谷(輪)、後に下がると山(こぶ)になる。輪の画素は入力の明るさが内側と同じなので、「入力が暗かった範囲内の画素より暗くならない」という順序のルールは発動しない。局所の単調なトーンカーブ案も試したが、輪が悪化(.626)して段差が出たため却下。

| 候補 | 輪 平均(p10) | 下端の暗い帯 | 黄葉 範囲内 Δ段 | 範囲外 平均/p99 2139・glass・1322 |
|---|---|---|---|---|
| 現行 | .631(.597) | .076 | 0 | .031/.131・.018/.133・.035/.134 |
| isos | .646(.603) | .028 | +.001 | .032/.133・.023/.178・.152/.504 |
| lseed | .758(.620) | .078 | +.025 | .044/.239・.019/.135・.036/.138 |
| lseed+isos | .759(.621) | .025 | +.026 | .045/.240・.024/.199・.152/.512 |
| 2 点目のスポイト(700,214) | .775 | — | 0 | 背景の葉に m .2–.5 |

## R90b — ring "2" (upper-left diagonal edge) located: order inversion from a range gap
- The user marked region 2 (x~460-640, y~230-470, from the white light spot down-left). A valley map along the smoothed-m
  normal shows the band running along the inner side of a notch in m (m .1-.4), not at the leaf outline.
- Cause: the notch is the same leaf brightened by the light-spot flare: OKLab L .76 vs seed .56, hue 92-94 deg (seed 97.5),
  chroma .156-.161 (seed .119, zC ~.5). The L term (l_weight .25) excludes it. After +1.6 stops the darker interior reaches
  L ~.87 while the unlifted notch stays ~.80-.83, so the order inverts and reads as a dark band.
- Threshold/condition tuning alone does not fix it:
  - include it (`local_seed.lseed3`: the local centre also drifts in L (cap .25) and log-chroma (cap .6); notch m .40 -> .95):
    the notch also gets +1.6 stops and blows out to white. Areas m>.5 also grow: IMGP1322 .096 -> .174, glass .091 -> .212
    (leaks onto the window frame and chandelier). A global l_weight of .1/.05 behaves the same way (glass area .183/.224).
  - keep it excluded: the inversion remains; isos (default) only partly fills (valley frac>.01 in region 2: current .098,
    isos .074).
  - wide isos (r64, rb96, sig8, gs6, delta .2, no wgf cap) visibly thins the band, but fails the acceptance on the other
    images: out 0-12 px mean/p99 IMGP1322 .249/.573, glass p99 .467, IMGP2139 .039/.181.
- Needed shape: lift the brighter same-object part just enough to keep it from being overtaken (order-preserving), not the
  full gain, and only for same-object pixels. This sits between the range decision and the gain rule; next step is a council
  on that form. Page section "R90b" (2x crops r2_*.jpg).

## R90c — council (5 x Fable: reframe A, reframe B, theory, verify, audit) on "the bright part must not be overtaken"
Recommendation: adopt `r90c_theory.olip` (kappa .9 fixed, no new control) on top of isos. Same-object test = chromaticity that is invariant to an
illumination scale (local a/L, b/L and hue; the flare notch is a pure intensity scale of the leaf, C/L .206 vs .214, additive veil 1.6 % of Y);
for same-object pixels brighter than the local in-range reference it floors the stops at s_ref - kappa (l - l_ref), lift only, one-sided (the
dark side gets nothing, which is what keeps glass/IMGP2139 clean). Round 2 (same yardstick, audit `r90c_audit.ring/leak` + stops_eval + verify
band metrics): hook band left/still >.01: current 1.00/100 %, isos .59/81 %, olip .44/50 %, olip+isos .36/38 %; no ridge or pale patch, new white
1 (36 with isos); glass mid-range p99 .109/.137 (limit .25); IMGP1322 unchanged by olip (olip+isos inherits isos' .152/.504). Alternatives, all
order-preserving tone-curve rules in colour space: reframe A `tone_extra` (monotone envelope of the seed's tone curve), reframe B `ramp`
(ancestor rule in hue + log(C/L)), verify `os085` (L term dropped on the bright side + slope): they remove the hook similarly but lift the glass
window frame uniformly (mid p99 .27-.31). Discarded: veiling-glare layer, Poisson/gradient domain (reduces to the same 1-D curve), bilateral
base/detail, chromaticity-only guide (R82 family), lit-variant second seed, absolute "set L" edit (UI change).
Measurement corrections (audit/verify): the ring is one connected band (24k px) from the notch past the flare round the top-left corner and along
the top edge; ring2_eval saw 44 % of it; notch_clip misses blow-out; stops_eval cannot see a grown range (lseed3 passed glass). The top-edge part
and corner arm have a different cause (hue drift at equal lightness, R89e/R90) and are untouched by every candidate: open, needs its own round.
Glass: 74 % of the lseed3 'leak' is the brighter centre of the window frame the eyedropper sits on (already inverted in current): a user call.
Unverified: other kappa, darkening edits, other strengths, other images, JS cost, user look at 1:1. Reports: runs/r89/council/r90c/*/REPORT*.md.

## R91 Lantern _DSF6470 top right: removing the blue fringe colour (lead alone; council stopped)
Setting (user): A = blue fringe (880,180) sat down, +1 stop, shade .75; B = cream wall (960,200) +1 stop, shade .25.
Yardstick r91_eval.py (input fringe mask F, x640–1024 y0–384, hue 230–300, C .02–.2, L .55–1.05). Ops: A sat x0 + 1 stop.
- Cause: the outer fringe is paler (C .2→.05); the range's log-chroma term leaves it at partial m, so "desaturate by m" keeps blue.
- desat_low (r91_desat.py, recommended): for a desaturating op only, weight = max(m, m' * smooth((C-.004)/.012)),
  where m' = the same range computed with each pixel's chroma raised to the seed chroma (direction kept) when C < C_seed.
  Lightness/hue ops keep m. fringe_C .017→.014, blue share .25→.10; near-range leak on others ~unchanged (p99 .012/.009/.005).
- desat_near (option): also max with hue membership (hw x1, no chroma/L term) x smooth(gblur(m,6)/.5).
  Blue .04, dab_cream .026→.020, but desaturates same-hue neighbours (DSF7937 rocks p99 .046, yellow .029).
  Gating by nearby highlight (max-filter L > .92–.95) cuts the leak only partly and loses the gain (blue .09–.10).
- Lightness order (Lviol) is unchanged by all: these are chroma-only changes. Page: R91 section of the comparison page.
