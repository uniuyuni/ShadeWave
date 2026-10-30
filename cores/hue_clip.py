"""色相と輝度を保つ [0,1] クリップの線形光コア (プレビュー表示・書き出しで共有)。

Kivy 非依存。入力は目的色空間の線形 RGB。最大チャンネルが 1 を超える画素だけを、
線形光の輝度 Y と OKLab の色相を保ったまま最大チャンネル = 1 になるまで無彩色側へ寄せる。
それ以外の画素は一切変更しない。
"""
import logging

import numpy as np
from numba import njit, prange

from threads import lock_numba

# OKLab (Ottosson) の係数。
_OK_M1 = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                   [0.0329845436, 0.9293118715, 0.0361456387],
                   [0.0482003018, 0.2643662691, 0.6338517070]], dtype=np.float64)
_OK_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)
_OK_M2_INV = np.linalg.inv(_OK_M2)
_D65_XY = np.array([0.3127, 0.3290], dtype=np.float64)

# RGB→XYZ(D65) 行列ごとの (輝度係数 Y 行, 線形RGB→OKLab LMS 行列 P, その逆) のキャッシュ。
_BASIS_CACHE = {}


def adapt_rgb_to_xyz_to_d65(rgb_to_xyz, whitepoint_xy):
    """色空間の RGB→XYZ 行列 (その白色点 whitepoint_xy で正規化されたもの) を、Bradford で D65 に順応させた行列にする。"""
    from effect_backends import colour_functions_reference as ref
    m = np.asarray(rgb_to_xyz, dtype=np.float64)
    adapted = ref._chromatic_adaptation_matrix(np.asarray(whitepoint_xy, dtype=np.float64),
                                               _D65_XY, 'Bradford') @ m
    if adapted.shape != (3, 3) or not np.all(np.isfinite(adapted)):
        raise ValueError("invalid RGB to XYZ matrix")
    return adapted


def _basis_from_matrix(rgb_to_xyz_d65):
    m = np.ascontiguousarray(rgb_to_xyz_d65, dtype=np.float64)
    key = m.tobytes()
    basis = _BASIS_CACHE.get(key)
    if basis is None:
        p = _OK_M1 @ m
        basis = (m[1].copy(), p, np.linalg.inv(p))
        _BASIS_CACHE[key] = basis
    return basis


def _cbrt(x):
    return -((-x) ** (1.0 / 3.0)) if x < 0.0 else x ** (1.0 / 3.0)


_cbrt = njit(fastmath=True, inline="always", cache=True)(_cbrt)

# NaN / inf の比較を壊さないよう、nnan / ninf は許可しない。
_FASTMATH = {"contract", "arcp", "reassoc", "nsz"}


@lock_numba
@njit(parallel=True, fastmath=_FASTMATH, cache=True)
def _over_range_mask_kernel(flat, mask):
    # flat: (N, 3) float32。いずれかのチャンネルが 1 を超える画素を 1 にする (NaN は 0)。
    for i in prange(flat.shape[0]):
        mask[i] = 1 if (flat[i, 0] > 1.0 or flat[i, 1] > 1.0 or flat[i, 2] > 1.0) else 0


# _desaturate_kernel が画素ごとに立てるフラグ (診断用の統計に集計する)。
_FLAG_BISECT = 1        # ニュートン法が収束せず二分法で解いた
_FLAG_DEGENERATE = 2    # 退化 (彩度 ≈ 0 など) または解なしで線形混合を使った
_FLAG_IMAGINARY = 4     # 入力が虚色 (LMS < 0) で、実色の境界へ寄せてから解いた
_FLAG_INRANGE = 8       # 虚色の境界へ寄せた時点で最大チャンネル <= 1 になり、そのまま出力した

# 直近の hue_preserving_clip01 の画素数統計 (診断・テスト用)。
last_stats = {"total": 0, "bisect": 0, "degenerate": 0, "imaginary": 0, "inrange_after_boundary": 0}


@njit(fastmath=_FASTMATH, cache=True)
def _solve_L(sc, y0, w, c00, c01, c02, c10, c11, c12):
    # 固定した色相と彩度倍率 sc で、Y = y0 となる L を二分法で解く (Y は L について単調増加)。
    lo = -1.5
    hi = 3.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        q0 = mid * c00 + sc * c10
        q1 = mid * c01 + sc * c11
        q2 = mid * c02 + sc * c12
        if w[0] * q0 * q0 * q0 + w[1] * q1 * q1 * q1 + w[2] * q2 * q2 * q2 < y0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(fastmath=_FASTMATH, cache=True)
def _bisect_pixel(y0, w, Pinv, c00, c01, c02, c10, c11, c12):
    # 色相 (a0,b0 の向き) と Y を固定したとき、最大チャンネルは彩度倍率 sc について単調増加なので、
    # sc ∈ [0,1] を二分法で挟み撃ちにする (内側で L を Y から解く)。収束が保証された解法。
    # 戻り値: (ok, r, g, b, sc)
    slo = 0.0
    shi = 1.0
    for _ in range(60):
        sc = 0.5 * (slo + shi)
        L = _solve_L(sc, y0, w, c00, c01, c02, c10, c11, c12)
        q0 = L * c00 + sc * c10
        q1 = L * c01 + sc * c11
        q2 = L * c02 + sc * c12
        a0 = q0 * q0 * q0
        a1 = q1 * q1 * q1
        a2 = q2 * q2 * q2
        r = Pinv[0, 0] * a0 + Pinv[0, 1] * a1 + Pinv[0, 2] * a2
        g = Pinv[1, 0] * a0 + Pinv[1, 1] * a1 + Pinv[1, 2] * a2
        b = Pinv[2, 0] * a0 + Pinv[2, 1] * a1 + Pinv[2, 2] * a2
        mx = max(r, max(g, b))
        if mx < 1.0:
            slo = sc
        else:
            shi = sc
    sc = 0.5 * (slo + shi)
    L = _solve_L(sc, y0, w, c00, c01, c02, c10, c11, c12)
    q0 = L * c00 + sc * c10
    q1 = L * c01 + sc * c11
    q2 = L * c02 + sc * c12
    a0 = q0 * q0 * q0
    a1 = q1 * q1 * q1
    a2 = q2 * q2 * q2
    r = Pinv[0, 0] * a0 + Pinv[0, 1] * a1 + Pinv[0, 2] * a2
    g = Pinv[1, 0] * a0 + Pinv[1, 1] * a1 + Pinv[1, 2] * a2
    b = Pinv[2, 0] * a0 + Pinv[2, 1] * a1 + Pinv[2, 2] * a2
    mx = max(r, max(g, b))
    yy = w[0] * a0 + w[1] * a1 + w[2] * a2
    ok = abs(mx - 1.0) < 1e-6 and abs(yy - y0) < 1e-6
    return ok, r, g, b, sc


@njit(fastmath=_FASTMATH, cache=True)
def _boundary_max_one(P, yrow, yy, j, k, target):
    # 実色の境界 (LMS_j = target) 上で、Y = yy かつ RGB_k = 1 となる点を線形 2 元連立で求める。
    # 残り 2 チャンネル (u, v) が [0,1] に収まり、全 LMS >= 0 のときだけ ok。
    i1 = (k + 1) % 3
    i2 = (k + 2) % 3
    a11 = P[j, i1]
    a12 = P[j, i2]
    a21 = yrow[i1]
    a22 = yrow[i2]
    b1 = target - P[j, k]
    b2 = yy - yrow[k]
    det = a11 * a22 - a12 * a21
    if abs(det) < 1e-12:
        return False, 0.0, 0.0, 0.0
    u = (b1 * a22 - a12 * b2) / det
    v = (a11 * b2 - a21 * b1) / det
    if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
        return False, 0.0, 0.0, 0.0
    c = np.zeros(3)
    c[k] = 1.0
    c[i1] = u
    c[i2] = v
    for q in range(3):
        if P[q, 0] * c[0] + P[q, 1] * c[1] + P[q, 2] * c[2] < 0.0:
            return False, 0.0, 0.0, 0.0
    return True, c[0], c[1], c[2]


@njit(fastmath=_FASTMATH, cache=True)
def _rgb_at(sc, y0, w, Pinv, c00, c01, c02, c10, c11, c12):
    # 色相と彩度倍率 sc を固定し、Y = y0 となる L で線形 RGB を返す。
    L = _solve_L(sc, y0, w, c00, c01, c02, c10, c11, c12)
    q0 = L * c00 + sc * c10
    q1 = L * c01 + sc * c11
    q2 = L * c02 + sc * c12
    a0 = q0 * q0 * q0
    a1 = q1 * q1 * q1
    a2 = q2 * q2 * q2
    return (Pinv[0, 0] * a0 + Pinv[0, 1] * a1 + Pinv[0, 2] * a2,
            Pinv[1, 0] * a0 + Pinv[1, 1] * a1 + Pinv[1, 2] * a2,
            Pinv[2, 0] * a0 + Pinv[2, 1] * a1 + Pinv[2, 2] * a2)


@njit(fastmath=_FASTMATH, cache=True)
def _cube_limited(sc_hi, y0, w, Pinv, c00, c01, c02, c10, c11, c12):
    # 同色相・同 Y・最大チャンネル = 1 の解 (彩度倍率 sc_hi) が RGB の立方体の外 (負のチャンネル) に出るとき、
    # 色相と Y を保ったまま彩度を下げ、立方体 [0,1]^3 に収まる最大の彩度を探す。
    # 彩度 0 は Y < 1 の無彩色なので必ず解がある。粗く走査して境界を挟み、二分法で詰める。
    # 結果は「あるチャンネル = 0」か「最大チャンネル = 1」のどちらか先に当たった境界上の点になる。
    n = 48
    hi = sc_hi
    lo = 0.0
    for q in range(1, n + 1):
        sc = sc_hi * (1.0 - q / n)
        r, g, b = _rgb_at(sc, y0, w, Pinv, c00, c01, c02, c10, c11, c12)
        if min(r, min(g, b)) >= 0.0 and max(r, max(g, b)) <= 1.0 + 1e-9:
            lo = sc
            break
        hi = sc
    for _ in range(50):
        sc = 0.5 * (lo + hi)
        r, g, b = _rgb_at(sc, y0, w, Pinv, c00, c01, c02, c10, c11, c12)
        if min(r, min(g, b)) >= 0.0 and max(r, max(g, b)) <= 1.0 + 1e-9:
            lo = sc
        else:
            hi = sc
    r, g, b = _rgb_at(lo, y0, w, Pinv, c00, c01, c02, c10, c11, c12)
    return max(r, 0.0), max(g, 0.0), max(b, 0.0)


@lock_numba
@njit(parallel=True, fastmath=_FASTMATH, cache=True)
def _desaturate_kernel(lin, y0, yrow, P, Pinv, M2, M2inv, out, flags):
    # lin: (N, 3) float64 線形 RGB (>=0, 最大チャンネル > 1, Y < 1)。out: (N, 3) float64。
    n = lin.shape[0]
    w = yrow @ Pinv                       # Y を LMS から直接求める行 (Y = w · LMS)
    nrow = P[:, 0] + P[:, 1] + P[:, 2]    # 無彩色 (1,1,1) の LMS
    for i in prange(n):
        r = lin[i, 0]
        g = lin[i, 1]
        b = lin[i, 2]
        yy = y0[i]
        flag = 0

        # 虚色 (LMS < 0): OKLab の色相が定義できない。同じ Y のまま線形光で無彩色側へ寄せ、
        # min(LMS) = 0 の実色の境界に乗せてから通常の解法に渡す。
        # 混合は LMS について線形 (LMS(t) = n + t (LMS - n), n は同じ Y の無彩色の LMS) なので、
        # 負のチャンネルごとに t = n_k / (n_k - LMS_k) と閉形式で求まり、最小の t を採る。
        lm0 = P[0, 0] * r + P[0, 1] * g + P[0, 2] * b
        lm1 = P[1, 0] * r + P[1, 1] * g + P[1, 2] * b
        lm2 = P[2, 0] * r + P[2, 1] * g + P[2, 2] * b
        if lm0 < 0.0 or lm1 < 0.0 or lm2 < 0.0:
            # 境界ちょうど (LMS = 0) だと再エンコードの丸めで負に戻るので、LMS に絶対値で少し余裕 (最大でも
            # 無彩色の LMS の半分) を残す。
            tb = 1.0
            jb = 0
            n0 = yy * nrow[0]
            n1 = yy * nrow[1]
            n2 = yy * nrow[2]
            e0 = min(5e-5, 0.5 * n0)
            e1 = min(5e-5, 0.5 * n1)
            e2 = min(5e-5, 0.5 * n2)
            if lm0 < 0.0:
                tb = (n0 - e0) / (n0 - lm0)
            if lm1 < 0.0:
                t1 = (n1 - e1) / (n1 - lm1)
                if t1 < tb:
                    tb = t1
                    jb = 1
            if lm2 < 0.0:
                t2 = (n2 - e2) / (n2 - lm2)
                if t2 < tb:
                    tb = t2
                    jb = 2
            kb = 0
            if g >= r and g >= b:
                kb = 1
            elif b >= r and b >= g:
                kb = 2
            r = yy + (r - yy) * tb
            g = yy + (g - yy) * tb
            b = yy + (b - yy) * tb
            flag |= 4
            if max(r, max(g, b)) <= 1.0:
                # 実色の境界ですでに範囲内 (最大チャンネル < 1)。同じ Y のまま、LMS_jb = 余裕 の境界上で
                # 最大チャンネル = 1 になる点 (元の最大チャンネル kb を 1 にする) へ動かせるなら動かす。
                ok2, br2, bg2, bb3 = _boundary_max_one(P, yrow, yy, jb, kb, min(5e-5, 0.5 * yy * nrow[jb]))
                if ok2:
                    r = br2
                    g = bg2
                    b = bb3
                out[i, 0] = r
                out[i, 1] = g
                out[i, 2] = b
                flags[i] = flag | 8
                continue

        m = max(r, max(g, b))
        k = 0
        if g >= r and g >= b:
            k = 1
        elif b >= r and b >= g:
            k = 2
        # 初期値: 線形光での無彩色混合 (Y を保ち最大チャンネルを 1 にする)
        t = (1.0 - yy) / max(m - yy, 1e-12)
        mr = yy + (r - yy) * t
        mg = yy + (g - yy) * t
        mb = yy + (b - yy) * t
        # 元の色と混合色の OKLab
        l0 = _cbrt(P[0, 0] * r + P[0, 1] * g + P[0, 2] * b)
        m0 = _cbrt(P[1, 0] * r + P[1, 1] * g + P[1, 2] * b)
        s0 = _cbrt(P[2, 0] * r + P[2, 1] * g + P[2, 2] * b)
        a0 = M2[1, 0] * l0 + M2[1, 1] * m0 + M2[1, 2] * s0
        b0 = M2[2, 0] * l0 + M2[2, 1] * m0 + M2[2, 2] * s0
        l1 = _cbrt(P[0, 0] * mr + P[0, 1] * mg + P[0, 2] * mb)
        m1 = _cbrt(P[1, 0] * mr + P[1, 1] * mg + P[1, 2] * mb)
        s1 = _cbrt(P[2, 0] * mr + P[2, 1] * mg + P[2, 2] * mb)
        L = M2[0, 0] * l1 + M2[0, 1] * m1 + M2[0, 2] * s1
        am = M2[1, 0] * l1 + M2[1, 1] * m1 + M2[1, 2] * s1
        bm = M2[2, 0] * l1 + M2[2, 1] * m1 + M2[2, 2] * s1
        c2 = a0 * a0 + b0 * b0
        sc = (am * a0 + bm * b0) / max(c2, 1e-20)
        sc = min(1.0, max(0.0, sc))
        # LMS' = L * c0 + sc * c1
        c00 = M2inv[0, 0]
        c01 = M2inv[1, 0]
        c02 = M2inv[2, 0]
        c10 = a0 * M2inv[0, 1] + b0 * M2inv[0, 2]
        c11 = a0 * M2inv[1, 1] + b0 * M2inv[1, 2]
        c12 = a0 * M2inv[2, 1] + b0 * M2inv[2, 2]

        if c2 < 1e-14:
            # 彩度 ≈ 0 (色相が定義できない) → 線形混合 (ほぼ無彩色なので差は出ない)
            out[i, 0] = mr
            out[i, 1] = mg
            out[i, 2] = mb
            flags[i] = flag | 2
            continue

        converged = False
        orr = mr
        og = mg
        ob = mb
        for it in range(31):
            q0 = L * c00 + sc * c10
            q1 = L * c01 + sc * c11
            q2 = L * c02 + sc * c12
            rr = Pinv[0, 0] * q0 * q0 * q0 + Pinv[0, 1] * q1 * q1 * q1 + Pinv[0, 2] * q2 * q2 * q2
            gg = Pinv[1, 0] * q0 * q0 * q0 + Pinv[1, 1] * q1 * q1 * q1 + Pinv[1, 2] * q2 * q2 * q2
            bb = Pinv[2, 0] * q0 * q0 * q0 + Pinv[2, 1] * q1 * q1 * q1 + Pinv[2, 2] * q2 * q2 * q2
            f1 = yrow[0] * rr + yrow[1] * gg + yrow[2] * bb - yy
            mx = max(rr, max(gg, bb))
            if k == 0:
                ck = rr
            elif k == 1:
                ck = gg
            else:
                ck = bb
            f2 = ck - 1.0
            if abs(f1) < 1e-7 and abs(mx - 1.0) < 1e-7:
                converged = True
                orr = rr
                og = gg
                ob = bb
                break
            if it == 30:
                break
            # ヤコビアン: d LMS'/dL = c0, d LMS'/ds = c1。 d rgb = Pinv @ (3 q^2 * dLMS')
            u0 = 3.0 * q0 * q0
            u1 = 3.0 * q1 * q1
            u2 = 3.0 * q2 * q2
            dlr = Pinv[0, 0] * u0 * c00 + Pinv[0, 1] * u1 * c01 + Pinv[0, 2] * u2 * c02
            dlg = Pinv[1, 0] * u0 * c00 + Pinv[1, 1] * u1 * c01 + Pinv[1, 2] * u2 * c02
            dlb = Pinv[2, 0] * u0 * c00 + Pinv[2, 1] * u1 * c01 + Pinv[2, 2] * u2 * c02
            dsr = Pinv[0, 0] * u0 * c10 + Pinv[0, 1] * u1 * c11 + Pinv[0, 2] * u2 * c12
            dsg = Pinv[1, 0] * u0 * c10 + Pinv[1, 1] * u1 * c11 + Pinv[1, 2] * u2 * c12
            dsb = Pinv[2, 0] * u0 * c10 + Pinv[2, 1] * u1 * c11 + Pinv[2, 2] * u2 * c12
            j11 = yrow[0] * dlr + yrow[1] * dlg + yrow[2] * dlb
            j12 = yrow[0] * dsr + yrow[1] * dsg + yrow[2] * dsb
            if k == 0:
                j21 = dlr
                j22 = dsr
            elif k == 1:
                j21 = dlg
                j22 = dsg
            else:
                j21 = dlb
                j22 = dsb
            det = j11 * j22 - j12 * j21
            if abs(det) < 1e-12:
                break
            dL = -(f1 * j22 - f2 * j12) / det
            dS = -(j11 * f2 - j21 * f1) / det
            # 残差が増える歩幅は半分にする (簡易ライン検索)。収束しなければ二分法に回す。
            merit = abs(f1) + abs(f2)
            step = 1.0
            L2 = L
            s2 = sc
            for _ in range(8):
                L2 = L + step * dL
                s2 = min(1.0, max(0.0, sc + step * dS))
                p0 = L2 * c00 + s2 * c10
                p1 = L2 * c01 + s2 * c11
                p2 = L2 * c02 + s2 * c12
                x0 = p0 * p0 * p0
                x1 = p1 * p1 * p1
                x2 = p2 * p2 * p2
                tr = Pinv[0, 0] * x0 + Pinv[0, 1] * x1 + Pinv[0, 2] * x2
                tg = Pinv[1, 0] * x0 + Pinv[1, 1] * x1 + Pinv[1, 2] * x2
                tb2 = Pinv[2, 0] * x0 + Pinv[2, 1] * x1 + Pinv[2, 2] * x2
                if k == 0:
                    tk = tr
                elif k == 1:
                    tk = tg
                else:
                    tk = tb2
                if abs(yrow[0] * tr + yrow[1] * tg + yrow[2] * tb2 - yy) + abs(tk - 1.0) < merit:
                    break
                step *= 0.5
            L = L2
            sc = s2

        if converged:
            fr = orr
            fg = og
            fb = ob
            if min(orr, min(og, ob)) < -1e-9:
                fr, fg, fb = _cube_limited(sc, yy, w, Pinv, c00, c01, c02, c10, c11, c12)
            out[i, 0] = fr
            out[i, 1] = fg
            out[i, 2] = fb
            flags[i] = flag
        else:
            # ニュートン法が収束しない画素は、収束が保証された二分法で解く。
            ok, br, bg, bb2, bsc = _bisect_pixel(yy, w, Pinv, c00, c01, c02, c10, c11, c12)
            if ok:
                fr = br
                fg = bg
                fb = bb2
                if min(br, min(bg, bb2)) < -1e-9:
                    fr, fg, fb = _cube_limited(bsc, yy, w, Pinv, c00, c01, c02, c10, c11, c12)
                out[i, 0] = fr
                out[i, 1] = fg
                out[i, 2] = fb
                flags[i] = flag | 1
            else:
                out[i, 0] = mr
                out[i, 1] = mg
                out[i, 2] = mb
                flags[i] = flag | 3


def _desaturate_same_hue_luma(lin, y0, basis):
    """線形 RGB (N,3, >=0, 最大チャンネル > 1, Y < 1) を、輝度 Y と OKLab 色相を保ったまま
    最大チャンネルがちょうど 1 になるまで無彩色側へ寄せる。

    線形光で無彩色と単純に混ぜると、OKLab の色相は 10° 以上ずれる(橙→黄寄り)。
    そこで (L, 彩度倍率 s) の 2 変数を、Y = y0 と 最大チャンネル = 1 の 2 式で解く。
    ニュートン法 (簡易ライン検索つき) で解き、収束しない画素は二分法 (最大チャンネルは s について
    単調) で解く。線形混合は彩度 ≈ 0 などの退化ケースだけ。件数は last_stats に集計する。
    """
    yrow, P, Pinv = basis
    out = np.empty_like(lin)
    flags = np.zeros(lin.shape[0], dtype=np.uint8)
    _desaturate_kernel(np.ascontiguousarray(lin), np.ascontiguousarray(y0), yrow, P, Pinv,
                       _OK_M2, _OK_M2_INV, out, flags)
    last_stats["total"] += int(lin.shape[0])
    last_stats["bisect"] += int(np.count_nonzero(flags & _FLAG_BISECT))
    last_stats["degenerate"] += int(np.count_nonzero(flags & _FLAG_DEGENERATE))
    last_stats["imaginary"] += int(np.count_nonzero(flags & _FLAG_IMAGINARY))
    last_stats["inrange_after_boundary"] += int(np.count_nonzero(flags & _FLAG_INRANGE))
    return out


def reset_stats():
    for key in last_stats:
        last_stats[key] = 0


def hue_preserving_clip_linear(lin, rgb_to_xyz_d65, inplace=False):
    """線形光の色相保存クリップ。

    lin: 目的色空間の線形 RGB (HxWx3 または Nx3, float32/float64)。rgb_to_xyz_d65: その色空間の
    RGB→XYZ 行列を Bradford で D65 に順応させたもの (adapt_rgb_to_xyz_to_d65)。
    最大チャンネルが 1 を超える (有限の) 画素だけを、負値を 0 にしたうえで、輝度 Y が 1 以上なら白、
    それ以外は Y と OKLab 色相を保って最大チャンネル = 1 になるまで寄せる (虚色の扱い・ロバストな解法・
    立方体内への制限・退化時の線形混合は _desaturate_kernel を参照)。他の画素は触らない。
    inplace=True なら lin を直接書き換えて返す (C-contiguous のときのみ)。
    """
    lin = np.asarray(lin)
    reset_stats()
    if lin.ndim not in (2, 3) or lin.shape[-1] != 3 or lin.size == 0 or lin.dtype not in (np.float32, np.float64):
        return lin if inplace else lin.copy()
    if inplace and lin.flags['C_CONTIGUOUS']:
        out = lin
    else:
        out = np.array(lin, copy=True, order='C')
    flat = out.reshape(-1, 3)
    mask = np.empty(flat.shape[0], dtype=np.uint8)
    _over_range_mask_kernel(flat, mask)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    sub = flat[idx].astype(np.float64)
    ok = np.isfinite(sub).all(axis=1)             # inf / NaN を含む画素は触らない
    if not ok.all():
        idx = idx[ok]
        sub = sub[ok]
        if idx.size == 0:
            return out
    res = clip_rows(np.maximum(sub, 0.0), rgb_to_xyz_d65)
    flat[idx] = res.astype(out.dtype, copy=False)
    return out


def clip_rows(rows, rgb_to_xyz_d65):
    """最大チャンネル > 1 と分かっている有限・非負の線形 RGB (N,3 float64) を寄せた結果を新しい配列で返す。

    画素の選別を呼び出し側で済ませている場合 (プレビューの表示後段など) に、再走査なしで使う。
    """
    basis = _basis_from_matrix(rgb_to_xyz_d65)
    y = rows @ basis[0]
    white = y >= 1.0
    if not white.any():
        return _desaturate_same_hue_luma(rows, y, basis)
    res = np.ones_like(rows)
    part = ~white
    if part.any():
        res[part] = _desaturate_same_hue_luma(rows[part], y[part], basis)
    return res
