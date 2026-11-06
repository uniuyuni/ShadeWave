# Film Grain V3 設計 (粒子モデル)

## なぜ作り直すか

V2 (格子補間ノイズを EV 空間で乗算) は次の理由で「黒い点を打っているだけ」に見えた。

| 問題 | 実測 (amount 50, size 30) |
| --- | --- |
| 粒の見え方が明るい中間調〜ハイライトで最大 | 表示値の std: 0EV 0.0155 / +1EV 0.0180 / +2EV 0.0169 |
| 白付近では暗い方向にしか振れない | +4EV の歪度 -0.71 (暗い点だけが残る) |
| 粒子の形がない | 格子上の値ノイズを smoothstep 補間したガウス雑音。モヤっとした斑 |
| 縮小プレビューでも強さを保つ | サイズを 0.35px で止めるので、画素単位のデジタルノイズになる |

## 実フィルムの性質と、この設計での対応

1. **粒は「粒子」**: 銀粒子・色素雲が偶然に重なった塊で、形は不規則、大きさはばらつく。
   → Boolean モデル (Poisson 配置の円盤の重なり)。円盤の半径は対数一様分布でばらつかせる。
   1 個 1 個はやや半透明 (小さな銀粒の集まりを 1 画素で見た状態)。
2. **粒はシャープ**: 引き伸ばしではグレインフォーカサーで粒そのものにピントを合わせるので、
   良いプリントほど粒の輪郭ははっきりしている。
   → 縁の幅は粒の大きさに関係なく 0.5px で固定 (大きくしてもぼかさない)。
3. **大きな粒は小さな粒の塊**: 粗い粒子のフィルムでも、丸い円盤が見えるわけではない。
   → 塊 (直径 D) と細かい粒 (直径 0.35D) の 2 スケールを混ぜる。
4. **トーンで粒の極性が変わる**: ネガ→プリント (スキャンしたネガも同じ) では、
   暗部 = ネガの薄い所 = 粒がまばら → **明るい粒がぽつぽつ**、ハイライト = 粒が密 → 隙間が暗い点。
   ただしハイライトはプリント (紙) の肩で強く圧縮され、粒はほとんど見えない。
   → 被覆率 u を「構造のトーン」とし、暗部ほど u を小さく (まばら＝正の歪度)、
   ハイライトは u を少しだけ上げる (負の歪度は弱く) 。
5. **粒が一番見えるのは中間調**: 暗部は (EV で見ると粒は大きいが) 暗いので目立ちにくく、
   ハイライトは紙の肩で消える。
   → 振幅 (EV) はハイライトに向けて下げる。Highlight スライダーは「ハイライトにどれだけ残すか」。
   HDR (>1) でも 0 にはしない (下限あり)。
6. **縮小して見ると粒は平均されて弱くなる**: プレビュー縮小で粒が 1 画素より小さくなるとき、
   書き出しを同じ縮小で見たのと同じく弱くなる。
7. **カラーフィルムは 3 層の色素の粒**: R/G/B に感光する層ごとに独立した色素雲があり、
   色素雲は銀粒より少し大きい。露出不足 (ネガの薄い暗部) では色の斑が強く出る。
   → Color > 0 のとき、チャンネルごとに独立した粒子場を作り (青の層は粗め)、
   暗部ほど独立した層の比率を上げる。

V2 から維持するもの: 乗算 (EV 空間) 適用 / 負値を作らない / 黒は黒のまま / 線形の平均を保つ /
中間調の強さの較正 (amount 50, size 1.5, color 0 で輝度 0.15-0.25 の相対 std 0.072) /
パラメータと UI (amount, size, roughness, shadow, highlight, color, seed) / 3 backend (reference, CPU, Metal)。

## アルゴリズム

入力 `grain_size` は粒の直径 D (px, 解像度スケール込み) 。`GrainEffect` は
`size_px = (0.60 + 6.40 * (gs/100)**1.4) * resolution_scale` を渡す (V2 の `max(0.35, scale)` の下限は外す。
下限が無いと縮小時に粒が細かくなりすぎるが、その分は下の「縮小時の減衰」で扱う)。

### 定数

```
LUMA        = (0.2880402, 0.7118741, 0.0000857)   # 線形 ProPhoto の Y (作業空間)
MID_GREY    = 0.18
EV_AMP      = 0.208      # amount 100 の中間調での ΔEV の std
D_MIN       = 0.6        # これより細かい粒は描かず、振幅を D/D_MIN 倍にする
NMAX        = 32         # 1 セルあたりの粒の上限
QUAD_N      = 256        # 半径分布の積分の分割数
SALT_MONO   = 0xA53A9D1B
SALT_FINE   = SALT_MONO ^ 0x5BD1E995
EDGE        = 0.5        # 粒の縁の幅 (px)。大きさに関係なく固定
SALT_LAYER  = (0x27D4EB2F, 0x165667B1, 0x9E3779B1)   # R, G, B の色素層
LAYER_SCALE = (1.3, 1.2, 1.6)                       # 色素雲の半径 (rbar 比)。青の層は粗め
```

### パラメータの写像

```
amount  in [0,100]; amount <= 0 なら入力をそのまま返す (float32)
rough   = clamp(roughness, 0, 100) / 100
D       = max(grain_size, 1e-3)
atten   = min(1, D / D_MIN);  D = max(D, D_MIN)
rbar    = D / 2                       # 塊の平均半径
q       = 0.2 + 0.7*rough             # 半径のばらつき: r = rbar * exp(q*(2U-1))
alpha   = 0.45 + 0.40*rough           # 1 粒の不透明度
beta    = 0.60 + 0.20*rough           # 細かい粒の混合比
Rs      = 0.12 + 0.20*rough           # 暗部で構造トーンを下げる幅
Rh      = 0.06 + 0.12*rough           # ハイライトで構造トーンを上げる幅
seed_eff = V2 と同じ (_grain_seed: seed==0 -> 0x6D2B79F5, ^ H*73856093, ^ W*19349663)
```

### 画素ごと

```
Y   = clamp(dot(max(rgb,0) with NaN->0, +inf->1e6), LUMA), 1e-6, 1e6)
ev  = log2(Y / MID_GREY)
t   = 2 / (1 + 2^(-0.6*(ev - 0.5))) - 1                    # (-1, 1)
u_s = 0.4 + t * (t < 0 ? Rs : Rh)                          # 構造トーン (被覆率)
S   = 1 + 1.5 * (shadow/100) * smoothstep01(-ev / 6)       # shadow, highlight は [0,100] に clamp
hf  = 0.2 + 0.9 * (highlight/100)
H   = 1 - (1 - hf) * smoothstep01((ev - 0.5) / 3.5)
amp = (amount/100) * EV_AMP * atten * S * H                # ΔEV の std

mono = sqrt(1-beta^2) * B(u_s, rbar, SALT_MONO, w=EDGE)
     + beta           * B(u_s, max(0.35*rbar, D_MIN/2), SALT_FINE, w=EDGE)
dEV_c = amp * mono                                          # c = R,G,B (color == 0)
if color > 0:
    cg = clamp(color,0,100)/100
    k  = clamp(cg * (1 + 1.5*smoothstep01(-ev/6)), 0, 1)    # 暗部ほど層ごとの独立した粒が強い
    layer_c = B(u_s, LAYER_SCALE[c]*rbar, SALT_LAYER[c], w=0.5 + 0.3*LAYER_SCALE[c]*rbar)
    dEV_c = amp * (sqrt(1-k^2) * mono + k * layer_c)        # 各チャンネルの分散は 1 のまま
out_c = rgb_c * 2^dEV_c ;  4 ch 目以降はコピー
```

### B(u, rbar, salt, w): 正規化した粒子場 (平均 0, 分散 1)

場ごとの定数 (ホストで 1 回計算):

```
w   = 縁の幅 (px)。mono の 2 場は EDGE、色素層は 0.5 + 0.3*半径 (色素雲は少し柔らかい)
r_i = rbar * exp(q*(2*((i+0.5)/QUAD_N) - 1)), i = 0..QUAD_N-1
A1(r), A2(r) = 柔らかい円盤 p(d)=clamp((r-d)/w + 0.5, 0, 1) の ∫p, ∫p^2:
   r >= w/2: A1 = pi*(r^2 + w^2/12)
             A2 = pi*(r-w/2)^2 + 2*pi*w*((r+w/2)/3 - w/4)
   r <  w/2: b = r + w/2;  A1 = pi*b^3/(3w);  A2 = pi*b^4/(6w^2)
A1m = mean_i A1(r_i);  A2m = mean_i A2(r_i)
rho = alpha * A2m / A1m
c   = rbar*exp(q) + w/2                     # セルの一辺。粒の外縁は中心から c 以内なので 3x3 セルで足りる
k_mu = c^2 / (alpha * A1m)
```

画素 (x, y) (中心 px = x+0.5, py = y+0.5):

```
L   = -log1p(-u);  mu = L * k_mu            # 1 セルあたりの粒の平均数
cx0 = floor(px/c); cy0 = floor(py/c)
prod = 1
for dy in -1..1, dx in -1..1:
    cx = cx0+dx; cy = cy0+dy                 # int。uint32 へは 2 の補数で巻き戻す
    hc = mix(seed_eff ^ salt ^ (uint32(cx)*0x8DA6B343) ^ (uint32(cy)*0xD8163841))
    U  = u01(hc)
    # Poisson の逆関数。U を固定して mu を増やすと n は単調に増える (粒が足されるだけで入れ替わらない)
    p = exp(-mu); F = p; n = 0
    while U > F and n < NMAX: n += 1; p *= mu/n; F += p
    for k in 0..n-1:
        hk = mix(hc ^ uint32((k+1)*0x9E3779B9))
        h2 = mix(hk ^ 0x85EBCA6B);  h3 = mix(h2 ^ 0xC2B2AE35)
        gx = (cx + u01(hk)) * c;  gy = (cy + u01(h2)) * c
        r  = rbar * exp(q*(2*u01(h3) - 1))
        d  = sqrt((px-gx)^2 + (py-gy)^2)
        prod *= 1 - alpha*clamp((r-d)/w + 0.5, 0, 1)
G     = 1 - prod                              # E[G] = u (Poisson の性質で厳密)
sigma = (1-u) * sqrt(max((1-u)^(-rho) - 1, 1e-12))   # 画素ごとの理論 std (厳密)
return (G - u) / sigma
```

`mix` は V2 の `mix_u32` (v^=v>>16; v*=0x7feb352d; v^=v>>15; v*=0x846ca68b; v^=v>>16)、
`u01(h) = ((h & 0xFFFFFF) + 0.5) / 16777216`。

画素ごとに自分の u から mu を決める (Newson et al. 2017 の画素単位アルゴリズムと同じ考え方)。
トーンの境目でも、同じセルの粒は暗い側では一部だけ、明るい側では追加分も含めて現れるので、模様は連続する。

## 試作での実測 (amount 50, size 30, color 0, 表示値 = 肩 + sRGB)

| EV | V2 std / 歪度 | V3 std / 歪度 |
| --- | --- | --- |
| -6 | 0.0027 / +0.16 | 0.0051 / +0.87 (明るい粒) |
| 0 | 0.0155 / +0.07 | 0.0155 / +0.16 |
| +2 | 0.0169 / -0.07 | 0.0123 / -0.08 |
| +3 | 0.0119 / -0.14 | 0.0063 / -0.16 |
| +4 | 0.0054 / -0.71 | 0.0029 / -0.23 |

色の粒 (Color 40, size 40, amount 70, EV の std。R-G の差):
V2 は暗部 / 中間 / 明部 = 0.026 / 0.024 / 0.026、V3 は 0.29 / 0.08 / 0.07。

## 計算量

1 つの場で 1 画素あたり平均 5〜20 粒 (u と roughness 次第)。mono は 2 場、color > 0 でさらに 3 場 (R/G/B の色素層)。
平均・分散は理論式で正規化するので、V2 の全画素の集計 (2 パス) は不要で 1 パスになる。
