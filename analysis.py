"""
Full analysis for:
"The Bosma effect in the SPARC database: a single global gas-scaling
factor for late-type rotation curves" (G. Kozas)

Running this script reproduces every quoted number in the paper, in
the order the paper presents them. Runtime: ~10-20 min (bootstraps).

Usage:  python analysis.py            (downloads SPARC data if absent)
        SPARC_DIR=/path python analysis.py   (use existing data dir)
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy import stats
from sparc_data import load_galaxies, vbar2, sq

RNG_BOOT, RNG_JOINT = 42, 7          # seeds used for the paper
B_BOOT, B_JOINT = 2000, 400          # bootstrap sizes used for the paper
KPC2M = 1e6 / 3.0857e19              # (km/s)^2/kpc -> m/s^2

gals = load_galaxies()
N = len(gals)

def pooled(gl, Ud):
    vo = np.concatenate([a[:, 1] for _, a in gl])
    vl2 = np.concatenate([vbar2(a, Ud) for _, a in gl])
    vg2 = np.concatenate([sq(a[:, 3]) for _, a in gl])
    return vo, vl2, vg2

def fit_gamma(gl, Ud):
    vo, vl2, vg2 = pooled(gl, Ud)
    f = lambda g: np.sum((vo - np.sqrt(np.maximum(vl2 + g**2 * vg2, 0)))**2)
    r = minimize_scalar(f, bounds=(0, 10), method="bounded")
    ss = np.sum((vo - vo.mean())**2)
    r2N = 1 - np.sum((vo - np.sqrt(vl2))**2) / ss
    return r.x, 1 - r.fun / ss, r2N

# =====================================================================
print("\n=== Sect. 3: global fit at fiducial Y_d = 0.5 ===")
g0, r2, r2N = fit_gamma(gals, 0.5)
print(f"Newtonian pooled R^2 = {r2N:.3f}")
print(f"gamma = {g0:.3f}, R^2 = {r2:.3f}")

vo, vl2, vg2 = pooled(gals, 0.5)
ev = np.concatenate([np.maximum(a[:, 2], 1) for _, a in gals])
fw = lambda g: np.sum(((vo - np.sqrt(np.maximum(vl2 + g**2 * vg2, 0))) / ev)**2)
gw = minimize_scalar(fw, bounds=(0, 10), method="bounded").x
print(f"error-weighted gamma = {gw:.2f}")

rng = np.random.default_rng(RNG_BOOT)
gs = np.array([fit_gamma([gals[j] for j in rng.integers(0, N, N)], 0.5)[0]
               for _ in range(B_BOOT)])
lo, hi = np.percentile(gs, [2.5, 97.5])
print(f"bootstrap ({B_BOOT}): gamma = {g0:.2f} +/- {gs.std():.2f}, "
      f"95% CI [{lo:.2f}, {hi:.2f}]")
print(f"gamma^2 = {g0**2:.1f}; HI-equivalent eta ~ 1.33*gamma^2 = "
      f"{1.33*g0**2:.0f}")

# =====================================================================
print("\n=== Sect. 4: Upsilon degeneracy and joint fit ===")
for U in (0.2, 1.2):
    print(f"  Y_d = {U}: gamma = {fit_gamma(gals, U)[0]:.2f}")

Ugrid = np.arange(0.30, 1.101, 0.01)
def joint(gl):
    best = (1e18, None, None)
    for U in Ugrid:
        vo, vl2, vg2 = pooled(gl, U)
        f = lambda g: np.sum((vo - np.sqrt(np.maximum(vl2 + g**2 * vg2, 0)))**2)
        r = minimize_scalar(f, bounds=(0, 10), method="bounded")
        if r.fun < best[0]:
            best = (r.fun, U, r.x)
    vo = np.concatenate([a[:, 1] for _, a in gl])
    return best[1], best[2], 1 - best[0] / np.sum((vo - vo.mean())**2)

Uj, gj, r2j = joint(gals)
print(f"joint fit: Y_d = {Uj:.2f}, gamma = {gj:.3f}, R^2 = {r2j:.3f}")
rng = np.random.default_rng(RNG_JOINT)
Us, Gs = [], []
for _ in range(B_JOINT):
    s = [gals[j] for j in rng.integers(0, N, N)]
    u, g, _ = joint(s)
    Us.append(u); Gs.append(g)
print(f"joint bootstrap ({B_JOINT}): Y_d = {Uj:.2f} +/- {np.std(Us):.3f}, "
      f"gamma = {gj:.2f} +/- {np.std(Gs):.2f}")

# =====================================================================
print("\n=== Sect. 5.1: gas-fraction correlation (at joint convention) ===")
UD = Uj
fg, ex = [], []
for _, a in gals:
    v = a[:, 1]; l2 = vbar2(a, UD); g2 = sq(a[:, 3])
    m = (v**2 > l2) & (v > 5) & (l2 > 0)
    if m.sum() < 3:
        continue
    ex.append(np.mean(np.sqrt(v[m]**2 - l2[m]) / np.maximum(v[m], 1)))
    fg.append(np.mean(g2[m] / np.maximum(l2[m], 1e-6)))
fg, ex = np.array(fg), np.array(ex)
rho, p = stats.spearmanr(fg, ex)
med = np.median(fg)
hi_, lo_ = ex[fg >= med], ex[fg < med]
_, pmw = stats.mannwhitneyu(hi_, lo_, alternative="greater")
q = np.quantile(fg, [0.25, 0.5, 0.75])
qm = [ex[fg <= q[0]].mean(), ex[(fg > q[0]) & (fg <= q[1])].mean(),
      ex[(fg > q[1]) & (fg <= q[2])].mean(), ex[fg > q[2]].mean()]
print(f"N = {len(fg)}; Spearman rho = {rho:.3f}, p = {p:.1e}")
print(f"gas-rich vs gas-poor: +{100*(hi_.mean()/lo_.mean()-1):.0f}% "
      f"(Mann-Whitney p = {pmw:.0e})")
print(f"quartile means: {[round(x,2) for x in qm]}")

# =====================================================================
print("\n=== Sect. 5.2: mass trend ===")
gi, vmax = [], []
for _, a in gals:
    v = a[:, 1]; l2 = vbar2(a, UD); g2 = sq(a[:, 3])
    if not ((v**2 > l2).mean() > 0.3 and np.sqrt(g2).max() > 5):
        continue
    fl = lambda g: np.sum((v - np.sqrt(np.maximum(l2 + g**2 * g2, 0)))**2)
    g = minimize_scalar(fl, bounds=(0, 30), method="bounded").x
    if 0.01 < g < 29:
        gi.append(g); vmax.append(np.sqrt(l2).max())
gi, vmax = np.array(gi), np.array(vmax)
r1, p1 = stats.spearmanr(gi, vmax)
sl, _, _, _, se = stats.linregress(np.log10(vmax), np.log10(gi))
print(f"N = {len(gi)}; median gamma_i = {np.median(gi):.2f}, "
      f"16-84% = [{np.percentile(gi,16):.1f}, {np.percentile(gi,84):.1f}]")
print(f"rho(gamma_i, Vmax) = {r1:.2f} (p = {p1:.1e}); "
      f"log-log slope = {sl:.2f} +/- {se:.2f}")
res, vm2 = [], []
for _, a in gals:
    v = a[:, 1]; l2 = vbar2(a, UD); g2 = sq(a[:, 3])
    res.append(np.mean((v - np.sqrt(l2 + gj**2 * g2)) / np.maximum(v, 1)))
    vm2.append(np.sqrt(l2).max())
r2t, p2t = stats.spearmanr(res, vm2)
print(f"global-model residual vs Vmax: rho = {r2t:.2f}, p = {p2t:.2f}")

# =====================================================================
print("\n=== Sect. 5.3: relation to the RAR ===")
gdag = 1.2e-10
rar = lambda gb: gb / (1 - np.exp(-np.sqrt(gb / gdag)))
EXg, DR, FG2, GB = [], [], [], []
for _, a in gals:
    r_ = a[:, 0]; v = a[:, 1]; l2 = vbar2(a, UD); g2 = sq(a[:, 3])
    m = (v**2 > l2) & (v > 5) & (l2 > 0) & (r_ > 0)
    if m.sum() < 3:
        continue
    gobs = v[m]**2 / r_[m] * KPC2M
    gb = l2[m] / r_[m] * KPC2M
    EXg.append(np.mean(np.sqrt(v[m]**2 - l2[m]) / np.maximum(v[m], 1)))
    DR.append(np.mean(np.log10(gobs) - np.log10(rar(gb))))
    FG2.append(np.mean(g2[m] / np.maximum(l2[m], 1e-6)))
    GB.append(np.log10(np.mean(gb)))
EXg, DR, FG2, GB = map(np.array, (EXg, DR, FG2, GB))
rr, _ = stats.spearmanr(EXg, DR)
rx = FG2 - np.poly1d(np.polyfit(GB, FG2, 1))(GB)
ry = EXg - np.poly1d(np.polyfit(GB, EXg, 1))(GB)
rp, pp = stats.spearmanr(rx, ry)
print(f"rho(excess, RAR residual) = {rr:.2f}")
print(f"partial rho(f_gas, excess | g_bar) = {rp:.2f}, p = {pp:.2f}")

# =====================================================================
print("\n=== Sect. 5.4: symmetric comparison with MOND ===")
vo, vl2, vg2 = pooled(gals, UD)
R = np.concatenate([a[:, 0] for _, a in gals])
GBAR = vl2 / R * KPC2M
SS = np.sum((vo - vo.mean())**2)
def rss_mond(a0):
    gp = GBAR / (1 - np.exp(-np.sqrt(GBAR / a0)))
    return np.sum((vo - np.sqrt(gp * R / KPC2M))**2)
ra = minimize_scalar(lambda x: rss_mond(x * 1e-10), bounds=(0.3, 5),
                     method="bounded")
a0 = ra.x * 1e-10
fB = lambda g: np.sum((vo - np.sqrt(np.maximum(vl2 + g**2 * vg2, 0)))**2)
RSS_B = minimize_scalar(fB, bounds=(0, 10), method="bounded").fun
print(f"MOND global a0 = {a0:.1e} m/s^2; "
      f"R^2: MOND {1-ra.fun/SS:.3f} vs Bosma {1-RSS_B/SS:.3f}")
n = len(vo)
print(f"pooled BIC difference (MOND - Bosma) = "
      f"{n*np.log(ra.fun/n) - n*np.log(RSS_B/n):.0f} (negative favours MOND)")

# =====================================================================
print("\n=== Sect. 6: boundary of validity (gas-poor end) ===")
fgAll = np.array([np.mean(sq(a[:, 3]) / np.maximum(vbar2(a, 0.5), 1e-6))
                  for _, a in gals])
order = np.argsort(fgAll)
poor, rich = order[:N // 4], order[-(N // 4):]
def outer(a, Ud):
    nn = len(a); sl_ = slice(2 * nn // 3, nn)
    return np.mean(a[sl_, 1] / np.maximum(np.sqrt(vbar2(a, Ud)[sl_]), 1))
for U in (0.5, 0.69, 1.0):
    ep = np.mean([outer(gals[i][1], U) for i in poor])
    er = np.mean([outer(gals[i][1], U) for i in rich])
    print(f"outer Vobs/Vbar at Y_d={U}: gas-poor {ep:.2f}, gas-rich {er:.2f}")
cnt = sum(1 for i in poor if abs(outer(gals[i][1], 1.0) - 1) < 0.10)
print(f"gas-poor quartile within 10% of Newton at Y_d=1: {cnt}/{len(poor)}")

def bestU(a, g, loU=0.3, hiU=0.8):
    v = a[:, 1]; g2 = sq(a[:, 3])
    f = lambda U: np.sum((v - np.sqrt(vbar2(a, U) + g**2 * g2))**2)
    return minimize_scalar(f, bounds=(loU, hiU), method="bounded").x
Ul = [0.5] * N
for _ in range(6):
    vo2 = np.concatenate([a[:, 1] for _, a in gals])
    vl22 = np.concatenate([vbar2(a, u) for (_, a), u in zip(gals, Ul)])
    vg22 = np.concatenate([sq(a[:, 3]) for _, a in gals])
    f = lambda g: np.sum((vo2 - np.sqrt(vl22 + g**2 * vg22))**2)
    gg = minimize_scalar(f, bounds=(0, 10), method="bounded").x
    Ul = [bestU(a, gg) for _, a in gals]
Ul = np.array(Ul)
half = fgAll < np.median(fgAll)
def meanres(idx, Us, g):
    out = []
    for k in np.where(idx)[0]:
        a = gals[k][1]; v = a[:, 1]
        out.append(np.mean((v - np.sqrt(vbar2(a, Us[k]) + g**2 * sq(a[:, 3])))
                           / np.maximum(v, 1)))
    return np.mean(out)
r_fix = meanres(half, np.full(N, 0.5), fit_gamma(gals, 0.5)[0])
r_free = meanres(half, Ul, gg)
print(f"gas-poor half mean residual: fixed Y=0.5 {r_fix:+.3f} -> "
      f"free Y in [0.3,0.8] {r_free:+.3f}")
print(f"gas-poor galaxies at the Y=0.8 ceiling: "
      f"{100*np.mean(Ul[half] > 0.79):.0f}%")

print("\nDone. Every number above appears in the paper.")
