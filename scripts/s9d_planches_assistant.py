"""Planches annotees de l'interpretation de l'assistant (voir s9c)."""
import sys,sqlite3,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
q=pd.read_parquet("data/processed/volve_qc.parquet")
con=sqlite3.connect("data/processed/bloc_a.db")
iv=pd.read_sql("select * from intervalles_reservoir",con).set_index("well")
fac=pd.read_sql('select well,top,base,"class" as cls from facies_reference where type=\'GENETIC FACIES\'',con)
COL={"OFFSHORE":"#7a7a7a","MARSH":"#6b8e23","TIDAL FLAT MUDDY":"#9c8a5a","LOWER SHOREFACE":"#bfe3c0","UPPER SHOREFACE":"#fff2a8","TIDAL BAR":"#8fbbe0","MOUTHBAR":"#c9a8e0","TIDAL CHANNEL":"#ffb870","TIDAL FLAT SANDY":"#e8d9a0"}
for well,tag,chunks in [("15/9-F-12","f12",1),("15/9-19A","19a",1),("15/9-F-14","f14",3)]:
    z0,z1=iv.loc[well,"top_m"]-15,iv.loc[well,"base_m"]+15
    w=q[(q.WELL==well)&q.DEPTH.between(z0,z1)].sort_values("DEPTH")
    edges=np.linspace(z0,z1,chunks+1)
    fig,axs=plt.subplots(1,3*chunks,figsize=(6.2*chunks,17),gridspec_kw={"width_ratios":[2.2,1.6,0.9]*chunks})
    for c in range(chunks):
        a,b=edges[c],edges[c+1]; s=w[w.DEPTH.between(a,b)]; ax=axs[3*c:3*c+3]
        ax[0].plot(s.GR_N,s.DEPTH,"k",lw=0.7); ax[0].set_xlim(0,150)
        ax[0].fill_betweenx(s.DEPTH,s.GR_N,150,color="#d9c9a3",alpha=0.4)
        ax[1].plot(s.RHOB,s.DEPTH,"r",lw=0.7); ax[1].set_xlim(1.95,2.95); t=ax[1].twiny(); t.plot(s.NPHI,s.DEPTH,"b",lw=0.7); t.set_xlim(0.45,-0.15); t.set_ylim(b,a)
        for r in fac[fac.well==well].itertuples():
            if r.base<a or r.top>b: continue
            n=r.cls.replace("F-",""); ax[2].axhspan(max(r.top,a),min(r.base,b),color=COL.get(n,"#ddd"))
            ax[2].text(0.5,(max(r.top,a)+min(r.base,b))/2,n.title().replace("Shoreface","SF").replace("Tidal ","T."),ha="center",va="center",fontsize=6)
        ax[2].set_xticks([])
        for k,x in enumerate(ax):
            x.set_ylim(b,a); x.set_yticks(np.arange(np.ceil(a/10)*10,b,10)); x.set_yticks(np.arange(np.ceil(a/2)*2,b,2),minor=True)
            x.grid(True,axis="y",which="major",color="0.5",lw=0.6); x.grid(True,axis="y",which="minor",color="0.85",lw=0.4); x.tick_params(labelsize=7)
            if k: x.set_yticklabels([])
        ax[0].set_title(f"{well} GR  {a:.0f}-{b:.0f}",fontsize=8)
    p=pd.read_csv("outputs/assistant_"+well.replace("/","_").replace(" ","")+".csv")
    C={"MFS":"#534AB7","TS":"#1b9e77","SB":"#D85A30"}
    for c in range(chunks):
        a,b=edges[c],edges[c+1]
        for r in p[(p.depth>=a)&(p.depth<b)].itertuples():
            for x in axs[3*c:3*c+3]: x.axhline(r.depth,color=C[r.kind],lw=1.8 if r.confiance=="forte" else 1.1,ls="-" if r.confiance!="faible" else "--")
            axs[3*c].text(148,r.depth,f"{r.kind} {r.depth:.1f}",ha="right",va="bottom",fontsize=7,color=C[r.kind],fontweight="bold")
    fig.suptitle(f"{well} - interpretation de l'ASSISTANT (trait epais = confiance forte, tirets = faible)",fontsize=9)
    fig.tight_layout(rect=(0,0,1,0.985)); fig.savefig("outputs/assistant_planche_"+well.replace("/","_").replace(" ","")+".png",dpi=110); plt.close(fig); print(tag)
