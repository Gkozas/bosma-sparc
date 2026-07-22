"""
Formal model comparison for the Bosma relation (Sect. 5.2 of the paper):
global gamma (1 param) vs per-galaxy gamma_i (171 params) vs a global
power law gamma(Vmax) (2 params), via BIC. Reproduces the Delta-BIC,
the 0.21 dex intrinsic scatter, and the 93%-of-ceiling statement.

Usage: python model_comparison.py   (expects SPARC data as in analysis.py)
"""
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy import stats
from sparc_data import load_galaxies, vbar2, sq

UD = 0.70                       # jointly-fitted convention (paper Eq. 5)
gals = [a for _, a in load_galaxies()]
N = len(gals)
n_tot = sum(len(a) for a in gals)

def parts(a):
    return a[:, 1], vbar2(a, UD), sq(a[:, 3])

VO = np.concatenate([parts(a)[0] for a in gals])
VL = np.concatenate([parts(a)[1] for a in gals])
VG = np.concatenate([parts(a)[2] for a in gals])
SS = np.sum((VO - VO.mean())**2)

# --- Model G: one global gamma ---
fG = lambda g: np.sum((VO - np.sqrt(np.maximum(VL + g**2*VG, 0)))**2)
rG = minimize_scalar(fG, bounds=(0, 10), method="bounded")
RSS_G = rG.fun

# --- Model I: individual gamma per galaxy ---
RSS_I, gi, vmax, fgas = 0.0, [], [], []
for a in gals:
    vo, vl, vg = parts(a)
    fl = lambda g: np.sum((vo - np.sqrt(np.maximum(vl + g**2*vg, 0)))**2)
    r = minimize_scalar(fl, bounds=(0, 30), method="bounded")
    RSS_I += r.fun
    gi.append(r.x)
    m = vl > 0
    vmax.append(np.sqrt(np.maximum(vl, 0)).max())
    fgas.append(np.mean(vg[m]/vl[m]))
gi, vmax, fgas = map(np.array, (gi, vmax, fgas))

# --- Model P: global power law gamma = g0 (Vmax/100)^alpha ---
def rss_P(p):
    g0, al = p
    tot = 0.0
    for a, vm in zip(gals, vmax):
        vo, vl, vg = parts(a)
        g = g0*(vm/100.0)**al
        tot += np.sum((vo - np.sqrt(np.maximum(vl + g**2*vg, 0)))**2)
    return tot
rP = minimize(rss_P, x0=[3.0, 0.14], method="Nelder-Mead")

BIC = lambda RSS, k: n_tot*np.log(RSS/n_tot) + k*np.log(n_tot)
bG, bI, bP = BIC(RSS_G, 1), BIC(RSS_I, N), BIC(rP.fun, 2)

print(f"galaxies={N}, points={n_tot}")
print(f"Global   : gamma={rG.x:.3f}  R2={1-RSS_G/SS:.3f}  BIC={bG:.0f}")
print(f"Individual: R2={1-RSS_I/SS:.3f}  BIC={bI:.0f}   DeltaBIC(I-G)={bI-bG:+.0f}")
print(f"PowerLaw : g0={rP.x[0]:.2f} alpha={rP.x[1]:.2f}  BIC={bP:.0f}  DeltaBIC(P-G)={bP-bG:+.0f}")
pos = (gi > 0.05) & (gi < 29)
print(f"gamma_i scatter: sigma(log10) = {np.log10(gi[pos]).std():.2f} dex; "
      f"16-84% = [{np.percentile(gi[pos],16):.2f}, {np.percentile(gi[pos],84):.2f}]")
r1,p1 = stats.spearmanr(gi[pos], vmax[pos]); r2,p2 = stats.spearmanr(gi[pos], fgas[pos])
print(f"structure: rho(gamma_i,Vmax)={r1:.2f} (p={p1:.0e}); rho(gamma_i,f_gas)={r2:.2f} (p={p2:.0e})")
print(f"one number attains {(1-RSS_G/SS)/(1-RSS_I/SS)*100:.0f}% of the per-galaxy ceiling")
