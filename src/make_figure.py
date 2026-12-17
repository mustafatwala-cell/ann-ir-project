import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys,os
R=sys.argv[1] if len(sys.argv)>1 else "work/results"
O=sys.argv[2] if len(sys.argv)>2 else "paper"
os.makedirs(O,exist_ok=True)
eff=pd.read_csv(f"{R}/efficiency.csv")
ef=pd.read_csv(f"{R}/effectiveness.csv")
ar=pd.read_csv(f"{R}/ann_recall.csv")
mrr=ef[(ef.split=="test")&(ef.measure=="RR(rel=1)@10")].set_index("run").value
rec=ar[ar.split=="test"].set_index("run")["ann_recall@10"]
eff["mrr"]=eff.run.map(mrr); eff["rec"]=eff.run.map(rec)
fl=eff[eff.family=="flat"].iloc[0]
groups=[("HNSW M=16",eff[(eff.family=="hnsw")&(eff.idx_M==16)],"#1f77b4","o","-"),
        ("HNSW M=32",eff[(eff.family=="hnsw")&(eff.idx_M==32)],"#17becf","s","-"),
        ("IVF nlist=1024",eff[(eff.family=="ivf")&(eff.idx_nlist==1024)],"#d62728","^","--"),
        ("IVF nlist=4096",eff[(eff.family=="ivf")&(eff.idx_nlist==4096)],"#ff7f0e","v","--")]
fig,axs=plt.subplots(1,2,figsize=(7.2,2.7))
for ax,col,yl in ((axs[0],"mrr","MRR@10 (test)"),(axs[1],"rec","ANN recall@10 vs. Flat (test)")):
    for n,g,c,m,ls in groups:
        g=g.assign(_p=g.search_efSearch.fillna(g.search_nprobe)).sort_values("_p")
        ax.plot(g.lat_mean_ms,g[col],color=c,marker=m,ls=ls,ms=4,lw=1.2,label=n)
    ax.scatter([fl.lat_mean_ms],[1.0 if col=="rec" else fl.mrr],color="k",marker="*",s=60,zorder=5,label="Flat (exact)")
    ax.set_xscale("log"); ax.set_xlabel("Mean single-query latency (ms, log)"); ax.set_ylabel(yl)
    ax.grid(alpha=.3,lw=.5); ax.tick_params(labelsize=7)
axs[0].axhline(0.4417,color="gray",ls=":",lw=1); axs[0].text(0.3,0.45,"BM25",fontsize=7,color="gray")
axs[0].legend(fontsize=6.5,loc="lower right",frameon=False)
plt.tight_layout(); plt.savefig(f"{O}/pareto.pdf"); plt.savefig(f"{O}/pareto.png",dpi=200)
