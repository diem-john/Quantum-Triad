"""Headless Danas visualizations of predeclared seed 42, not a selected best seed."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.phase9_conformal import METHODS, prediction_sets
from src.phase10_analysis import key


def case_figures(out, dataset, scores, part, timestamps, bus, roster, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    folder = out/"danas_figures"; folder.mkdir()
    geo = pd.read_csv(dataset/"grid_buses.csv").set_index("bus_id").loc[bus]
    links = pd.read_csv(dataset/"grid_branches.csv")
    closed = links[links.normally_closed == True]
    order = np.argsort(timestamps,kind="stable")
    stamps = pd.to_datetime(timestamps[order],unit="s",utc=True).strftime("%m-%d %H:%M")
    t = order[len(order)//2] # predetermined middle chronological snapshot, not selected by outcome
    stamp = pd.to_datetime(timestamps[t],unit="s",utc=True).strftime("%Y-%m-%d %H:%M UTC")
    cmap=ListedColormap(["#c8c8c8","#277baf","#b82032","#e9b348"])
    norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
    records=[]
    for p,r in zip(scores,roster):
        codes={}
        for method in METHODS:
            a=prediction_sets(p,fits[*key(r),method]["q_hat"])
            codes[method]=a[...,0].astype(int)+2*a[...,1].astype(int)
        # Full scored case data for all seeds and replicates; figures use only a fixed seed.
        for i,s in enumerate(part.snapshot_id):
            for j,b in enumerate(bus):
                records.append(dict(seed=r["seed"],model=r["model"],id=r["id"],snapshot_id=s,
                    origin_utc_s=int(timestamps[i]),bus_id=int(b),label=int(part.y[i,j]),score=float(p[i,j]),
                    selected_prediction=int(p[i,j]>=r["original_threshold"]),
                    pooled_bus_set=int(codes["pooled_bus"][i,j]),storm_max_set=int(codes["storm_max"][i,j])))
        if r["seed"]!=42 or r["replicate"]>1:continue
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
        title=f'{r["model"]} | {r["id"]} | seed 42'
        fig.suptitle(title,fontsize=11)
        for ax,x,label,colour,normal in (
            (axes[0,0],part.y,"Observed synthetic risk label","coolwarm",None),
            (axes[0,1],p,"Frozen model score","viridis",None),
            (axes[1,0],codes["pooled_bus"],"Pooled bus conformal set",cmap,norm),
            (axes[1,1],codes["storm_max"],"Storm-max conformal set",cmap,norm)):
            kw={"norm":normal} if normal is not None else {"vmin":0,"vmax":1}
            im=ax.imshow(x[order].T,aspect="auto",origin="lower",cmap=colour,**kw)
            ax.set_title(label);ax.set_yticks(np.arange(0,len(bus),4),bus[::4]);ax.set_ylabel("Bus")
            ax.set_xticks(np.arange(len(stamps)),stamps,rotation=45,ha="right",fontsize=7)
            bar=fig.colorbar(im,ax=ax,shrink=.8)
            if normal is not None:
                bar.set_ticks([0,1,2,3],labels=["empty","{0}","{1}","{0,1}"])
        fig.savefig(folder/f'{r["model"]}__{r["id"]}__heatmap.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
        fig.suptitle(f"{title}\n{stamp} | fixed middle snapshot")
        for ax,data,label,colour,normal in ((axes[0],p[t],"Frozen risk score","viridis",None),
                        (axes[1],codes["storm_max"][t],"Storm-max prediction set",cmap,norm)):
            for row in closed.itertuples():
                pts=geo.loc[[row.from_bus,row.to_bus]]
                ax.plot(pts.longitude,pts.latitude,color="#a0a0a0",linewidth=1,zorder=1)
            kw={"norm":normal} if normal is not None else {"vmin":0,"vmax":1}
            im=ax.scatter(geo.longitude,geo.latitude,c=data,cmap=colour,s=60,edgecolors="#303030",linewidths=.3,zorder=2,**kw)
            for b,row in geo.iterrows():ax.annotate(str(b),(row.longitude,row.latitude),xytext=(3,3),textcoords="offset points",fontsize=7)
            ax.set_title(label);ax.set_xlabel("Longitude (°E)");ax.set_ylabel("Latitude (°N)")
            bar=fig.colorbar(im,ax=ax,shrink=.75)
            if normal is not None:bar.set_ticks([0,1,2,3],labels=["empty","{0}","{1}","{0,1}"])
        fig.savefig(folder/f'{r["model"]}__{r["id"]}__grid.png',dpi=140);plt.close(fig)
    pd.DataFrame(records).to_csv(out/"danas_bus_scores_and_sets.csv",index=False)
