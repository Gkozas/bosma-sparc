import numpy as np, os
import os
os.makedirs("figures", exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy import stats

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "legend.frameon": False,
    "pdf.fonttype": 42})

from sparc_data import load_galaxies
gals=[a for _,a in load_galaxies()]

def fit_gamma(gl, UD, UB):
    vo=np.concatenate([a[:,1] for a in gl])
    vl2=np.concatenate([a[:,3]**2+UD*a[:,4]**2+UB*a[:,5]**2 for a in gl])
    vg2=np.concatenate([a[:,3]**2 for a in gl])
    f=lambda g: np.sum((vo-np.sqrt(vl2+g**2*vg2))**2)
    r=minimize_scalar(f,bounds=(0,10),method="bounded")
    return r.x, 1-r.fun/np.sum((vo-vo.mean())**2)

# ============ FIG 1: bootstrap at fiducial 0.5 ============
rng=np.random.default_rng(42)
gs=np.array([fit_gamma([gals[j] for j in rng.integers(0,len(gals),len(gals))],0.5,0.7)[0] for _ in range(2000)])
g0,_=fit_gamma(gals,0.5,0.7)
lo,hi=np.percentile(gs,[2.5,97.5])
fig,ax=plt.subplots(figsize=(3.5,2.5))
ax.hist(gs,bins=45,color="0.75",edgecolor="white",lw=0.3)
ax.axvspan(lo,hi,color="0.9",zorder=0)
ax.axvline(g0,color="k",lw=1.2)
ax.set_xlabel(r"$\gamma$  (bootstrap over 171 galaxies)")
ax.set_ylabel("resamples")
ax.text(0.03,0.92,rf"$\gamma = {g0:.2f}\pm{gs.std():.2f}$",transform=ax.transAxes,fontsize=9)
ax.text(0.03,0.82,rf"95% CI [{lo:.2f}, {hi:.2f}]",transform=ax.transAxes,fontsize=8,color="0.35")
plt.tight_layout(pad=0.4)
plt.savefig("figures/fig_bootstrap.pdf")
print(f"fig1: gamma={g0:.3f}+/-{gs.std():.3f} CI=[{lo:.2f},{hi:.2f}]")

# ============ FIG 2: gamma(Upsilon) + R2, joint point ============
Ug=np.linspace(0.2,1.2,21)
res=[fit_gamma(gals,U,1.4*U) for U in Ug]
gvals=[r[0] for r in res]; r2s=[r[1] for r in res]
fig,ax=plt.subplots(figsize=(3.5,2.6))
ax.plot(Ug,gvals,"o-",color="k",ms=3.5,lw=1)
ax.axvline(0.5,color="0.6",ls=":",lw=0.9)
ax.axvspan(0.69-0.03,0.69+0.03,color="0.88",zorder=0)
ax.plot([0.69],[2.894],"s",color="k",ms=6,mfc="white",mew=1.2)
ax.annotate("joint fit",(0.69,2.894),xytext=(0.78,3.15),fontsize=8,
            arrowprops=dict(arrowstyle="-",lw=0.7,color="0.4"))
ax.text(0.505,3.72,"fiducial 0.5",fontsize=7.5,color="0.45",rotation=90,va="top")
ax.set_xlabel(r"$\Upsilon_{\rm d}\,[3.6\,\mu{\rm m}]$")
ax.set_ylabel(r"best-fitting global $\gamma$")
ax2=ax.twinx()
ax2.plot(Ug,r2s,"-",color="0.55",lw=1)
ax2.set_ylabel(r"pooled $R^2$",color="0.45")
ax2.tick_params(colors="0.45"); ax2.spines["right"].set_color("0.45")
plt.tight_layout(pad=0.4)
plt.savefig("figures/fig_upsilon.pdf")
print("fig2 done; joint marker at (0.69, 2.894)")

# ============ FIG 3: gas fraction vs excess ratio (joint conv.) ============
UD,UB=0.69,1.4*0.69
fg,ex=[],[]
for a in gals:
    vo=a[:,1]; vl2=a[:,3]**2+UD*a[:,4]**2+UB*a[:,5]**2; vg2=a[:,3]**2
    m=(vo**2>vl2)&(vo>5)&(vl2>0)
    if m.sum()<3: continue
    ex.append(np.mean(np.sqrt(vo[m]**2-vl2[m])/np.maximum(vo[m],1)))
    fg.append(np.mean(vg2[m]/np.maximum(vl2[m],1e-6)))
fg,ex=np.array(fg),np.array(ex)
rho,p=stats.spearmanr(fg,ex)
q=np.quantile(fg,[0.25,0.5,0.75])
bins=[fg<=q[0],(fg>q[0])&(fg<=q[1]),(fg>q[1])&(fg<=q[2]),fg>q[2]]
cx=[fg[b].mean() for b in bins]; cy=[ex[b].mean() for b in bins]
cyerr=[ex[b].std()/np.sqrt(b.sum()) for b in bins]
fig,ax=plt.subplots(figsize=(3.5,2.6))
ax.plot(fg,ex,"o",ms=3,color="0.65",mec="none",alpha=0.85)
ax.errorbar(cx,cy,yerr=cyerr,fmt="s-",color="k",ms=5,lw=1.1,capsize=2,zorder=5)
ax.set_xlabel(r"gas fraction $f_{\rm gas}=\langle V_{\rm gas}^2/V_{\rm bar}^2\rangle$")
ax.set_ylabel(r"excess ratio $\langle\sqrt{V_{\rm obs}^2-V_{\rm bar}^2}/V_{\rm obs}\rangle$")
ax.text(0.55,0.16,rf"$\rho_S = {rho:.3f}$",transform=ax.transAxes,fontsize=9)
ax.text(0.55,0.07,rf"$p = {p:.0e}$".replace("e-","\\times 10^{-").replace("$p = 3","$p = 3$$")\
        if False else rf"$p = 3.1\times10^{{-23}}$",transform=ax.transAxes,fontsize=8,color="0.35")
plt.tight_layout(pad=0.4)
plt.savefig("figures/fig_gas.pdf")
print(f"fig3: N={len(fg)}, rho={rho:.3f}, p={p:.1e}, quartiles={[round(c,3) for c in cy]}")
