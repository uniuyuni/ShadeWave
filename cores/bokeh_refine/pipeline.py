"""玉ボケ補正の流れ（採用構成 v23b）: 解析 analyze → 描き直し render、と 1 件キャッシュ付きの refine_bokeh。

入力は線形 ProPhoto float32 の (H, W, 3)。段:
  1. 検出         detect（候補）→ geometry（円の当てはめ）
  2. 重なり再検出  overlap.find_overlapped
  3. 段階 1        flatten.stage1（孤立＋重なり、中心の校正 pipk と trust もここ）
                  → overlap.detect_weak ＋ flatten.add_independent（rim / trms で外れた玉・弱い玉を独立に）
  4. 取り消し      gates.veto_balls（樹皮・髪）＋ gates.stage1_reject（群れ・細かい模様）→ gates.revert
  5. 輪型          ring.ring_detect → ring.ring_correct → gates.ring_accept
                  → 段階 1 の玉に残った縁の輪にも、同じ補正を続けてかける（5b）
  6. arcband       重なりを横切る弧の高域をならす（輪型玉ボケは対象外）→ 補正した玉の外を入力に戻す（_restore_outside）
  7. 筋の保護      protect.protect（細い直線・弧の筋の補正を戻す。変えていない画素は入力のまま）

analyze は Texture 100 の結果のうち、入力と違う画素を含む TILE×TILE のタイルだけを持つ（Analysis）。
render(img, ana, strength) は各画素で out = s·T + (1−s)·img（s = strength/100）。s=1 で v23b、s=0 で入力とビット一致。
各段は画素ごとに RGB 共通の倍率で変えているので、s を変えても色比は保たれる。
"""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from . import arcband, cache, detect, flatten, gates, geometry, native, overlap, protect, ring
from .config import DEFAULT_CONFIG
from .util import Yf, noise_model, ss

TILE = 128   # 差分タイルの一辺（画素）


@dataclass
class Analysis:
    """解析の結果。tiles は (y0, x0, T)、T は Texture 100 の出力のうちそのタイルの部分（float32、入力と違う画素を 1 つ以上含む）。
    rep は各段の個数と時間（rep['t']）。"""
    shape: tuple
    tiles: list = field(default_factory=list)
    rep: dict = field(default_factory=dict)

    @property
    def active(self):
        """描き直しで変わる画素があるか（タイルの一覧。空なら補正なし）。"""
        return self.tiles

    @property
    def nbytes(self):
        return sum(T.nbytes for _, _, T in self.tiles)


def find_balls(img, cfg, clip_levels=None):
    """候補の検出と円の当てはめ。戻り discs（BokehDisc）。reasons が空でないものは幾何の門で落ちた理由。"""
    cl = detect.resolve_clip_levels(img, clip_levels, cfg)
    Y = detect.luma(img)
    eps = detect.log_eps(detect.noise_y(img), cfg)
    cands = detect.detect_candidates(Y, eps, cfg)
    geoms, _ = geometry.find_geometries(Y, img, cl, eps, cands, cfg)
    return geometry.build_discs(geoms, cfg)


def analyze(img, config=None, trust='auto', keep_stages=False, log=None, clip_levels=None):
    """img: 線形 float32 (H,W,3)。trust: 中心の校正を信じず広域探索を出発点にするか。'auto' = 段階 1 の判定（校正に使えた玉ボケが 30 個未満、
    rms > 0.15、係数が範囲外のどれか）。True/False も渡せる（v23b は 0267 だけ True にしていた）。
    戻り Analysis。rep は各段の個数・時間、keep_stages=True なら途中の画像（f3, v22）と玉の一覧も入れる。"""
    c = DEFAULT_CONFIG if config is None else config
    log = log or (lambda s: None)
    img = np.ascontiguousarray(img, dtype=np.float32)
    # 重い計算は C++ 版があればそちらで行う（値は同じ）
    fl, ga, ri = (native,) * 3 if native.enabled() else (flatten, gates, ring)
    rep = dict(t={}); tm = time.perf_counter
    def lap(k, t0): rep['t'][k] = round(tm() - t0, 1); log(f'  {k}: {rep["t"][k]}s')
    # 1-2. 検出
    t0 = tm(); discs = find_balls(img, c, clip_levels); lap('detect', t0)
    t0 = tm(); new = overlap.find_overlapped(img, discs, c.overlap); lap('overlap', t0)
    rep.update(discs=len(discs), discs_ok=sum(1 for d in discs if not d.reasons), new=len(new))
    # 3. 段階 1
    t0 = tm(); f3, done3, sk, info3 = fl.stage1(img, discs, c.flat, extra=new); f3 = f3.astype(np.float32); lap('flat3', t0)
    pipk = info3['pipk']; trust_ = info3['trust'] if trust == 'auto' else bool(trust)
    rep.update(pipk=tuple(float(x) for x in pipk), trust_auto=bool(info3['trust']), trust=trust_)
    st = {id(d): 'done' for d, _ in done3}; st.update({id(d): w for d, w in sk})
    alld = [d for d in discs if not d.reasons] + list(new)
    tg_a = [d for d in alld if st.get(id(d)) in ('rim', 'trms')]
    balls3 = [dict(cx=d.cx, cy=d.cy, R=d.radius, c5=i['c5']) for d, i in done3]
    t0 = tm(); weak = overlap.detect_weak(img, discs, new, c.weak, c.weak_gate)
    out8, done8 = flatten.add_independent(f3, tg_a + weak, alld + weak, pipk, trust_, c.flat, c.weak.arc_min); lap('flat8', t0)
    ball_all = balls3 + [dict(cx=d.cx, cy=d.cy, R=d.radius, c5=i['c5']) for d, i in done8]
    # 4. 取り消し
    t0 = tm(); vset = ga.veto_balls(img, ball_all, c.veto, c.veto.evidence); nveto = len(vset)
    ki = [i for i in range(len(ball_all)) if i not in vset]
    z1, hp1 = ga.stage1_features(img, [ball_all[i] for i in ki], [(d.cx, d.cy, d.radius) for d in discs if not d.reasons]); rj = gates.stage1_reject([ball_all[i] for i in ki], z1, hp1, c.stage1)
    vset |= {ki[j] for j in rj}
    out8v = gates.revert(out8, img, [ball_all[i] for i in vset], c.veto.revert_scale); keep = [b for i, b in enumerate(ball_all) if i not in vset]; lap('veto_gate1', t0)
    rep.update(flat3=len(done3), flat8=len(done8), stage1=len(ball_all), veto=nveto, gate1=len(rj), keep=len(keep))
    # 5. 輪型
    t0 = tm(); cands = ring.ring_detect(img, keep, c.ring_detect)
    def in_bigger_ball(q):
        return any(d.radius >= c.ring_detect.inner_ratio * q[2] and math.hypot(d.cx - q[0], d.cy - q[1]) < c.ring_detect.inner_dist * d.radius
                   for d in discs if not d.reasons)
    cands = [q for q in cands if not in_bigger_ball(q)]; lap('ring_detect', t0)
    nm = noise_model(Yf(out8v).astype(np.float32)); allk = keep + [dict(cx=q[0], cy=q[1], R=q[2]) for q in cands]
    t0 = tm(); ZC = gates.ring_z_all(img, cands); CX = {q: gates.ring_ctx(keep, *q) for q in cands}; lap('gateA_z', t0)
    tr = cKDTree(np.array([[b['cx'], b['cy']] for b in allk]).reshape(-1, 2) if allk else np.zeros((1, 2)) - 1e9)
    t0 = tm(); out = out8v.copy(); done = []; rej = {}
    def rc(q):                                          # 輪型補正の計算は out8v だけを読むので候補ごとに並列。採否と書き込みは元の順に
        cx, cy, R = q
        nb = [(allk[j]['cx'], allk[j]['cy'], allk[j]['R']) for j in tr.query_ball_point([cx, cy], 3 * R + 60) if math.hypot(allk[j]['cx'] - cx, allk[j]['cy'] - cy) > 0.5 * R]
        return ri.ring_correct(out8v, cx, cy, R, nb, pipk, trust_, nm, c.ring)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        RC = list(ex.map(rc, cands))
    for q, r in zip(cands, RC):
        if r[0] is None: rej[str(r[1])[:5]] = rej.get(str(r[1])[:5], 0) + 1; continue
        box, d, info = r
        if not gates.ring_accept(ZC[q], info['c_med'], CX[q], c.ring_gate): rej['gateA'] = rej.get('gateA', 0) + 1; continue
        ring.apply_dY(out, box, d, out8v); done.append((q, info))
    lap('ring_correct', t0)
    # 5b. 縁の輪。段階 1 は玉の中だけを平らにして縁の明るさを残すので、縁に三日月形の輪が残る玉がある。
    #     ここまでの結果でもう一度輪を探し、段階 1 の玉に重なるものへ輪型の補正を続けてかける（門は 5 と同じ）。
    t0 = tm(); base = out.copy()
    def on_flat_ball(q):
        return (any(math.hypot(q[0] - b['cx'], q[1] - b['cy']) < 0.5 * min(q[2], b['R']) for b in keep)
                and not any(math.hypot(q[0] - d[0], q[1] - d[1]) < 0.7 * min(q[2], d[2]) for d, _ in done))
    rims = [q for q in ring.ring_detect(base, [], c.ring_detect) if on_flat_ball(q)]
    nm2 = noise_model(Yf(base).astype(np.float32)); ZR = gates.ring_z_all(base, rims); nrim = 0; edges = []
    def rr(q):
        cx, cy, R = q
        nb = [(allk[j]['cx'], allk[j]['cy'], allk[j]['R']) for j in tr.query_ball_point([cx, cy], 3 * R + 60) if math.hypot(allk[j]['cx'] - cx, allk[j]['cy'] - cy) > 0.5 * R]
        return ri.ring_correct(base, cx, cy, R, nb, pipk, trust_, nm2, c.ring)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        RR = list(ex.map(rr, rims))
    for q, r in zip(rims, RR):
        if r[0] is None or not gates.ring_accept(ZR[q], r[2]['c_med'], gates.ring_ctx(keep, *q), c.ring_gate): continue
        ball = min(keep, key=lambda b: math.hypot(q[0] - b['cx'], q[1] - b['cy']))
        rim = (ball, dict(cx=q[0], cy=q[1], c5=(q[2], 0.0, 0.0, 0.0, 0.0))); edges.append(rim)
        core = _inside(r[0], ball, replace(c.edge, edge0=-5.0, edge1=-2.0))      # 縁の帯を除いた内側
        w = np.maximum(_inside(r[0], ball, c.edge), _inside_rim(r[0], rim, c.edge))
        ring.apply_dY(out, r[0], _keep_light_inside(r[1], w, core), base); nrim += 1
    rep.update(rim_cands=len(rims), rim_done=nrim); lap('rim', t0)
    # 6. arcband
    t0 = tm(); v22 = _restore_outside(arcband.arcband(out, keep, c.arcband), img, keep, edges, [q for q, _ in done], c.edge); lap('arcband', t0)
    rep.update(ring_cands=len(cands), ring_done=len(done), ring_rej=rej)
    balls = [dict(cx=b['cx'], cy=b['cy'], R=b['R']) for b in keep] + [dict(cx=q[0], cy=q[1], R=q[2]) for q, i in done]
    if keep_stages: rep.update(f3=f3, v22=v22, balls=balls, ring_done_list=[(tuple(float(x) for x in q), i['pip'] is not None) for q, i in done])
    # 7. 筋の保護
    t0 = tm(); res = protect.protect(img, v22, balls, c.protect); lap('protect', t0)
    t0 = tm(); tiles = make_tiles(img, res); lap('tiles', t0)
    rep.update(tiles=len(tiles), tile=TILE, tiles_mb=round(sum(T.nbytes for _, _, T in tiles) / 2**20, 1))
    return Analysis(shape=img.shape, tiles=tiles, rep=rep)



def _inside(box, b, c):
    """玉 b（段階 1 が当てはめた外形 c5 を持つ）の中を 1、外形から外へ c.edge1 px 離れた所から先を 0 とする重み。box の大きさの float32。"""
    y0, y1, x0, x1 = box; yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xx - b['cx'], yy - b['cy']
    d = np.hypot(dx, dy) - arcband.r50f(b['c5'], np.arctan2(dy, dx))
    return (1 - ss((d - c.edge0) / (c.edge1 - c.edge0))).astype(np.float32)


def _inside_rim(box, rim, c):
    """縁の補正をかけた輪 rim = (玉, 見つけた輪の円) の中の重み。重なった玉では、外形が縁の輪より内側に当てはまることがあるので、輪の円も玉の中とする。
    輪の検出は数 px ずれることがあるので、外形から rim_slack px までに限る（限らないと、玉の外に暗い線と明るい線が残った）。"""
    ball, circle = rim; wide = replace(c, edge0=c.edge0 + c.rim_slack, edge1=c.edge1 + c.rim_slack)
    return np.minimum(_inside(box, circle, c), _inside(box, ball, wide))


def _keep_light_inside(d, w, core):
    """引き量 d を玉の中 (重み w) に収める。外へ配れなくなった光は、玉の内側 (重み core) へ均等に返し、光の量を変えない。

    縁から引く量は弱めない。弱めると、消したい縁の三日月が残る。
    """
    e = d * w; n = float(core.sum())
    return e if n < 1 else e - (float(e.sum()) - float(d.sum())) / n * core


def _restore_outside(out, img, keep, rims, rings, c):
    """補正した玉の外を入力に戻す。段階 1 のぼかしの裾や縁の補正が、玉の外へ数 px はみ出すため。out を書き換える。

    keep   段階 1 の玉（外形まで。_inside）
    rims   縁の補正をかけた輪（_inside_rim）
    rings  輪型の玉 (cx, cy, R)。補正の支えが 1.2R まであるので、その範囲は残す
    """
    H, W = img.shape[:2]; w = np.zeros((H, W), np.float32)
    for b, weight, item in [(b, _inside, b) for b in keep] + [(r[1], _inside_rim, r) for r in rims]:
        h = int(math.ceil(abs(b['c5'][0]) + np.abs(b['c5'][1:]).sum() + c.edge1)) + 1; cx, cy = int(round(b['cx'])), int(round(b['cy']))
        box = (max(cy - h, 0), min(cy + h + 1, H), max(cx - h, 0), min(cx + h + 1, W))
        if box[0] < box[1] and box[2] < box[3]:
            sub = w[box[0]:box[1], box[2]:box[3]]; np.maximum(sub, weight(box, item, c), out=sub)
    for cx, cy, R in rings:
        h = int(1.2 * R) + 4; y0, y1, x0, x1 = max(int(cy) - h, 0), min(int(cy) + h + 2, H), max(int(cx) - h, 0), min(int(cx) + h + 2, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]; w[y0:y1, x0:x1][np.hypot(xx - cx, yy - cy) < 1.2 * R + 2] = 1     # 中心の微調整 (±2 px) のぶん広げる
    part = w < 1
    out[part] = img[part] + w[part][:, None] * (out[part] - img[part])
    return out


def make_tiles(img, out, tile=TILE):
    """入力 img と Texture 100 の出力 out から、違う画素を含むタイルだけを切り出す。"""
    H, W = img.shape[:2]
    ch = np.any(out != img, axis=-1)
    nby, nbx = -(-H // tile), -(-W // tile)
    p = np.zeros((nby * tile, nbx * tile), bool); p[:H, :W] = ch
    blk = p.reshape(nby, tile, nbx, tile).any(axis=(1, 3))
    return [(int(by) * tile, int(bx) * tile, np.array(out[by * tile:(by + 1) * tile, bx * tile:(bx + 1) * tile], dtype=np.float32, copy=True))
            for by, bx in zip(*np.nonzero(blk))]


def render(img, ana, strength=100.0):
    """描き直し。strength 0〜100（範囲外は丸める）。img は解析に使ったものと同じ画像。"""
    img = np.asarray(img, dtype=np.float32)
    if img.shape != tuple(ana.shape): raise ValueError(f'shape {img.shape} != {ana.shape}')
    s = min(max(float(strength) / 100.0, 0.0), 1.0)
    out = np.array(img, dtype=np.float32, copy=True)
    if s <= 0.0: return out
    a, b = np.float32(s), np.float32(1.0 - s)
    for y0, x0, T in ana.tiles:
        sub = out[y0:y0 + T.shape[0], x0:x0 + T.shape[1]]
        if s >= 1.0: sub[...] = T; continue
        np.copyto(sub, a * T + b * sub, where=T != sub)
    return out


def get_analysis(img, clip_levels=None, config=None):
    """キャッシュ付きの解析（メモリに 1 件、ディスクに数件）。戻り値 (解析, キャッシュに当たったか)。キーは画像の指紋・白飛びレベル・設定。"""
    cfg = DEFAULT_CONFIG if config is None else config
    key = cache.cache_key(img, clip_levels, cfg)
    ana = cache.cache_get(key)
    if ana is not None:
        return ana, True
    img = np.ascontiguousarray(img, dtype=np.float32)
    saved = cache.disk_get(key, img)
    if saved is not None:
        ana = Analysis(shape=img.shape, tiles=make_tiles(img, saved[0]), rep=saved[1])
    else:
        ana = analyze(img, cfg, clip_levels=clip_levels)
        cache.disk_put(key, img, render(img, ana), ana.rep)
    cache.cache_put(key, ana)
    return ana, saved is not None


def analysis_name(img, clip_levels=None, config=None):
    """この画像の解析をディスクに置くときの名前（cache.read_entry / write_entry）。"""
    return cache.disk_name(cache.cache_key(img, clip_levels, DEFAULT_CONFIG if config is None else config))


def refine_bokeh(img, texture_strength=100.0, clip_levels=None, return_analysis=False, config=None):
    """解析（キャッシュ）+ 描き直し。補正する画素が無ければ入力のコピーを返す。"""
    ana, _ = get_analysis(img, clip_levels, config)
    out = render(img, ana, texture_strength)
    if return_analysis:
        return out, ana
    return out


def summary_text(analysis):
    """解析の要約（UI のラベル）。"""
    if analysis is None or not analysis.rep:
        return ""
    r = analysis.rep
    return f"{r.get('keep', 0)} discs, {r.get('ring_done', 0)} rings"


def cached_summary():
    """このプロセスのキャッシュにある解析の要約（無ければ空文字）。"""
    ana = cache.cached_analysis()
    return summary_text(ana) if ana is not None else ""
