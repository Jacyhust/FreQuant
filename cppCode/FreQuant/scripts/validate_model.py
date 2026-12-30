#!/usr/bin/env python3
"""Reproducible synthetic model checks; not a real-data ANN benchmark."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
from scipy.spatial.distance import cdist
from numpy.polynomial.legendre import leggauss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/runs/model"
FIG = ROOT / "figures/model"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
NODES, WEIGHTS = leggauss(64)
U, W = (NODES + 1) / 2, WEIGHTS / 2
SEEDS = [17, 42, 103]
SIZES = [16, 64, 256, 1024, 4096]
SIGMAS = [0.25, 1.0, 3.0]
REPS = 64

def probabilities(sigma, t):
    t = np.asarray(t, dtype=float)
    def density(v):
        return np.exp(-0.5*(v/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
    left = density(t[:, None]-U)
    right = density(t[:, None]+U)
    p = 2*np.sum((left+right)*(1-U)*W, axis=1)
    p[t == 0] *= 0.5
    return p

def moment(sigma):
    # Fourier series for E[f(1-f)], f = fractional part of sigma*G.
    k = np.arange(1, max(20, int(2/sigma))+1, dtype=float)
    return sigma*sigma + 1/6 - np.sum(np.exp(-2*np.pi*np.pi*k*k*sigma*sigma)/(k*k))/(np.pi*np.pi)

def write_csv(name, rows):
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save(name):
    plt.savefig(FIG/(name+".pdf"), bbox_inches="tight")
    plt.savefig(FIG/(name+".png"), dpi=180, bbox_inches="tight")
    plt.close()

started = time.perf_counter()
plt.rcParams.update({"font.size":9, "axes.spines.top":False,
                     "axes.spines.right":False, "pdf.fonttype":42})

# Compare quadrature with independently integrated triangular probabilities.
max_quad_error = 0.
for sig in [.02, .1, .25, 1, 3, 10]:
    ts = np.arange(int(10*sig)+4)
    ps = probabilities(sig, ts)
    assert abs(ps.sum()-1)<2e-9, (sig, ps.sum())
    assert abs(np.dot(ps,ts*ts)-moment(sig))<2e-7
    for t in range(min(5,len(ts))):
        value=2*quad(lambda z:max(0.,1-abs(z-t))*np.exp(-z*z/(2*sig*sig))/(np.sqrt(2*np.pi)*sig),
                     max(0,t-1), t+1, points=[t] if t else None,
                     epsabs=1e-12)[0]
        max_quad_error=max(max_quad_error,abs(value-ps[t]))
assert max_quad_error<2e-9

# Exact-model distribution checks, with a tail bin retained.
dist_rows=[]
fig,axs=plt.subplots(1,3,figsize=(9,2.55))
for ax,sig in zip(axs,SIGMAS):
    cutoff=int(np.ceil(8*sig))+3
    ts=np.arange(cutoff+1)
    p=probabilities(sig,ts)
    empirical=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        D=np.abs(np.floor(rng.normal(0,sig,100000)+rng.uniform(size=100000))).astype(int)
        counts=np.bincount(np.minimum(D,cutoff+1),minlength=cutoff+2)/len(D)
        theory=np.r_[p,max(0,1-p.sum())]
        tv=.5*np.abs(counts-theory).sum()
        empirical.append(counts[:-1])
        for t,pt,emp in zip(range(cutoff+2),theory,counts):
            dist_rows.append(dict(sigma=sig,seed=seed,t=t,tail_bin=int(t==cutoff+1),
                                  theoretical=pt,empirical=emp,total_variation=tv))
    ax.plot(ts,p,"o-",label="Exact law",ms=3)
    ax.plot(ts,np.mean(empirical,axis=0),"x",label="Monte Carlo")
    ax.set(xlabel="Absolute bucket difference",ylabel="Probability",
           title=rf"$\sigma={sig:g}$")
axs[0].legend(fontsize=8)
fig.tight_layout();save("model_distribution")
write_csv("distribution.csv",dist_rows)

# Likelihood grid followed by a local scalar optimization on exact probabilities.
grid=np.geomspace(.005,12,1001)
ts=np.arange(100)
log_grid=np.log(np.maximum(np.array([probabilities(v,ts) for v in grid]),1e-300))
moment_grid=np.array([moment(v) for v in grid])
assert np.all(np.diff(moment_grid)>0)

def calibrated(value):
    if value<=0: return 0.
    # Monotone interpolation is only the initialization.
    guess=float(np.interp(value,moment_grid,grid))
    lo=max(.00001,guess*.8);hi=max(guess*1.2,.01)
    for _ in range(42):
        mid=(lo+hi)/2
        if moment(mid)<value:lo=mid
        else:hi=mid
    return (lo+hi)/2

def mle(hist):
    nz=np.flatnonzero(hist)
    h=hist[nz].astype(float)
    i=int(np.argmax(log_grid[:,nz]@h))
    lo=grid[max(0,i-1)];hi=grid[min(len(grid)-1,i+1)]
    if lo==hi:return float(lo)
    def negll(v):return -float(h@np.log(np.maximum(probabilities(v,nz),1e-300)))
    result=minimize_scalar(negll,bounds=(lo,hi),method="bounded",
                           options={"xatol":1e-10})
    candidates=[(result.fun,result.x),(negll(lo),lo),(negll(hi),hi)]
    return float(min(candidates)[1])

records=[]
timings={"mle_sec":0.,"moment_sec":0.,"calibration_sec":0.,"calls":0}
for sig in SIGMAS:
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        differences=np.abs(np.floor(rng.normal(0,sig,(REPS,max(SIZES)))+
                                    rng.uniform(size=(REPS,max(SIZES))))).astype(int)
        for s in SIZES:
            for rep,D in enumerate(differences[:,:s]):
                t0=time.perf_counter();v=float(np.mean(D.astype(float)**2));raw=np.sqrt(v)
                timings["moment_sec"]+=time.perf_counter()-t0
                t0=time.perf_counter();cal=calibrated(v)
                timings["calibration_sec"]+=time.perf_counter()-t0
                hist=np.bincount(D,minlength=100)[:100]
                assert D.max()<100
                t0=time.perf_counter();ml=mle(hist)
                timings["mle_sec"]+=time.perf_counter()-t0;timings["calls"]+=1
                records.append(dict(sigma=sig,seed=seed,s=s,replicate=rep,
                                    raw=raw,calibrated=cal,mle=ml,moment=v))
    print("Convergence completed for sigma",sig,flush=True)
write_csv("estimates.csv",records)

aggregated=[]
fig,axs=plt.subplots(1,3,figsize=(9,2.7))
for ax,sig in zip(axs,SIGMAS):
    for method,label in [("raw","Raw moment"),("calibrated","Calibrated moment"),("mle","Exact likelihood")]:
        rmses=[]
        for s in SIZES:
            vals=np.array([r[method] for r in records if r["sigma"]==sig and r["s"]==s])
            row=dict(sigma=sig,s=s,method=method,n_replicates=len(vals),
                     bias=float(vals.mean()-sig),sd=float(vals.std(ddof=1)),
                     rmse=float(np.sqrt(np.mean((vals-sig)**2))))
            aggregated.append(row);rmses.append(row["rmse"])
        ax.loglog(SIZES,rmses,"o-",label=label,ms=3)
    floor=np.sqrt(moment(sig))-sig
    ax.axhline(floor,color=".45",ls=":",label="Raw asymptotic bias")
    ref=[aggregated[-5]["rmse"]*np.sqrt(SIZES[0]/s) for s in SIZES]
    ax.loglog(SIZES,ref,"--",color=".6",label=r"$s^{-1/2}$ reference")
    ax.set(xlabel="Independent projections s",ylabel="Distance-parameter RMSE",
           title=rf"$\sigma={sig:g}$")
axs[0].legend(fontsize=6.8)
fig.tight_layout();save("model_convergence")
write_csv("convergence.csv",aggregated)

# Approximation errors: keep the approximate mass, do not normalize it away.
approx=[]
for sig in np.geomspace(.05,8,100):
    ts=np.arange(int(np.ceil(10*sig))+4)
    exact=probabilities(sig,ts)
    c=np.where(ts==0,1.,2.)
    surrogate=c*np.exp(-ts*ts/(2*sig*sig))/(np.sqrt(2*np.pi)*sig)
    error=np.abs(exact-surrogate)
    bound=c/(12*np.sqrt(2*np.pi)*sig**3)
    assert np.all(error<=bound+2e-10)
    approx.append(dict(sigma=sig,max_absolute_error=float(error.max()),
                       maximum_bound=float(bound.max()),
                       surrogate_mass=float(surrogate.sum()),
                       exact_mass=float(exact.sum()),
                       raw_squared_bias=moment(sig)-sig*sig))
write_csv("approximation.csv",approx)
fig,axs=plt.subplots(1,2,figsize=(7,2.6))
axs[0].loglog([r["sigma"] for r in approx],[r["max_absolute_error"] for r in approx],label="Measured max. error")
axs[0].loglog([r["sigma"] for r in approx],[r["maximum_bound"] for r in approx],"--",label="Uniform bound")
axs[0].set(xlabel=r"$\sigma$",ylabel="Absolute probability error");axs[0].legend(fontsize=7)
axs[1].semilogx([r["sigma"] for r in approx],[r["surrogate_mass"] for r in approx])
axs[1].axhline(1,ls="--",color=".6")
axs[1].set(xlabel=r"$\sigma$",ylabel="Surrogate probability mass")
fig.tight_layout();save("model_approximation")

# Synthetic finite encoders: hold the box and width fixed within each paired ablation.
ablation=[];finite=[]
for seed in SEEDS:
    rng=np.random.default_rng(seed);d=64
    centers=rng.normal(size=(16,d))*2
    scale=np.geomspace(.25,2,d)
    def sample(n):
        return centers[rng.integers(16,size=n)]+rng.normal(size=(n,d))*scale
    train=sample(2048);base=sample(4096);queries=sample(256)
    exact=cdist(queries,base)
    gt=np.argsort(exact,axis=1)[:,:10]
    rid=rng.integers(len(base),size=len(queries))
    gauss=rng.normal(size=(d,d))/np.sqrt(d)
    ortho,rmat=np.linalg.qr(rng.normal(size=(d,d)))
    ortho=ortho@np.diag(np.sign(np.diag(rmat)))
    for projection,A in [("gaussian_scaled",gauss),("orthogonal",ortho)]:
        tr=train@A.T;db=base@A.T;qq=queries@A.T
        lb,ub=np.quantile(tr,[.0025,.9975],axis=0)
        width=float(np.max(ub-lb)/16);fitted=-(lb+ub)/2
        for offset,b in [("uniform_shift",fitted+rng.uniform(0,width,d)),("fitted",fitted)]:
            for clipped in [False,True]:
                def encode(z):
                    code=np.floor((z+b)/width+8)
                    return np.clip(code,0,15) if clipped else code
                dc=encode(db);qc=encode(qq)
                est=width*np.sqrt(cdist(qc,dc,"sqeuclidean"))
                nearest=np.argsort(est,axis=1)[:,:100]
                recall=np.mean([len(set(t)&set(pred[:10]))/10 for t,pred in zip(gt,nearest)])
                candidate=np.mean([len(set(t)&set(pred))/10 for t,pred in zip(gt,nearest)])
                # Random-pair and true-neighbor distance errors separately.
                random_error=est[np.arange(len(queries)),rid]-exact[np.arange(len(queries)),rid]
                near_error=np.take_along_axis(est-exact,gt,axis=1)
                ablation.append(dict(seed=seed,projection=projection,offset=offset,
                                     clipped=int(clipped),bits=4 if clipped else "unbounded",
                                     width=width,recall10=recall,candidate_recall100=candidate,
                                     random_rmse=float(np.sqrt(np.mean(random_error**2))),
                                     neighbor_rmse=float(np.sqrt(np.mean(near_error**2))),
                                     clipped_base_fraction=float(np.mean((db<-b-8*width)|(db>-b+8*width))) if clipped else 0.,
                                     clipped_query_fraction=float(np.mean((qq<-b-8*width)|(qq>-b+8*width))) if clipped else 0.))
                if projection=="orthogonal" and offset=="fitted" and clipped:
                    lower=-b-8*width;upper=-b+8*width
                    tq=np.linalg.norm(qq-np.clip(qq,lower,upper),axis=1)
                    tx=np.linalg.norm(db-np.clip(db,lower,upper),axis=1)
                    for i in range(len(queries)):
                        for j in np.r_[gt[i],rid[i]]:
                            error=abs(est[i,j]-exact[i,j]);bound=width*np.sqrt(d)+tq[i]+tx[j]
                            assert error<=bound+1e-9
                            finite.append(dict(seed=seed,query=i,neighbor=int(j in gt[i]),
                                               distance=float(exact[i,j]),error=float(error),
                                               bound=float(bound),error_over_bound=float(error/bound)))
    print("Finite encoder completed for seed",seed,flush=True)
write_csv("encoder_ablation.csv",ablation);write_csv("finite_bound.csv",finite)
fig,axs=plt.subplots(1,2,figsize=(7,2.6))
for near,label in [(0,"Random pair"),(1,"True neighbor")]:
    vals=np.array([r["error_over_bound"] for r in finite if r["neighbor"]==near])
    axs[0].plot(np.sort(vals),np.arange(1,len(vals)+1)/len(vals),label=label)
axs[0].set(xlabel="Actual error / bound",ylabel="Empirical CDF")
axs[0].legend(fontsize=8);axs[0].axvline(1,color=".6",ls=":")
near=[r for r in finite if r["neighbor"]]
axs[1].scatter([r["distance"] for r in near[::8]],[r["error"] for r in near[::8]],s=5,alpha=.35,label="Error")
axs[1].scatter([r["distance"] for r in near[::8]],[r["bound"] for r in near[::8]],s=5,alpha=.25,label="Bound")
axs[1].set(xlabel="True neighbor distance",ylabel="Absolute error / bound");axs[1].legend(fontsize=7)
fig.tight_layout();save("finite_encoder_bound")

tv=max(r["total_variation"] for r in dist_rows)
summary=dict(scope="Synthetic validation only; not a real-data ANN or production timing benchmark",
             seeds=SEEDS,replicates_per_seed=REPS,projections=SIZES,
             sigmas=SIGMAS,distribution_samples_per_seed=100000,
             likelihood_interval=[.005,12],likelihood_grid_points=len(grid),
             max_probability_quadrature_error=max_quad_error,max_distribution_tv=tv,
             bound_pairs=len(finite),max_error_over_bound=max(r["error_over_bound"] for r in finite),
             median_error_over_bound=float(np.median([r["error_over_bound"] for r in finite])),
             timings=timings,elapsed_sec=time.perf_counter()-started,
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2),flush=True)
