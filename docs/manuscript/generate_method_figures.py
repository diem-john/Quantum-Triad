"""Generate original BarbeQ methods illustrations from frozen code geometry.
Run from the repository root: python docs/manuscript/generate_method_figures.py
PNG (400 dpi) for Word, vector PDF for publication, no external visual assets.
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.grid_geometry import bus_geometry, BRANCHES, BUS_IDS, COASTLINE_LON
OUT=Path(__file__).resolve().parent/"figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,"ps.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
INK="#152b42"; BLUE="#14779e"; TEAL="#16847a"; PURPLE="#6746a3"; GOLD="#b47718"; RED="#b53d44"; GRAY="#6d7a86"; LIGHT="#f4f6f8"
def finish(fig,name):
    fig.savefig(OUT/f"{name}.png",dpi=400,bbox_inches="tight",pad_inches=.14,facecolor="white")
    fig.savefig(OUT/f"{name}.pdf",bbox_inches="tight",pad_inches=.14,facecolor="white")
    plt.close(fig)
def box(ax,x,y,w,h,label,detail="",color=INK,fs=11,fc="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.09",
                               facecolor=fc,edgecolor=color,lw=1.4))
    if detail:
        ax.text(x+w/2,y+h*.62,label,ha="center",va="center",fontweight="bold",color=color,fontsize=fs)
        ax.text(x+w/2,y+h*.28,detail,ha="center",va="center",fontsize=fs-1,color=INK,linespacing=1.3)
    else: ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontweight="bold",color=color,fontsize=fs)
def arr(ax,x,y,xx,yy,color=GRAY,style="-",bend=0):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=12,lw=1.4,
                             linestyle=style,color=color,connectionstyle=f"arc3,rad={bend}"))
def panel(ax,label):
    ax.text(0,1.03,label,transform=ax.transAxes,ha="left",va="bottom",fontweight="bold",color=INK,fontsize=12)
def empty(ax,xlim,ylim):
    ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.axis("off")

# 1. Actual deterministic geographic geometry and observation clock.
coords,exposure=bus_geometry()
fig,(ax,tl)=plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.15,1]},layout="constrained")
panel(ax,"(a) Synthetic Chiayi network")
for u,v,r,x,k in BRANCHES:
    if k=="Fixed":
        ax.plot([coords[u][0],coords[v][0]],[coords[u][1],coords[v][1]],color=INK,lw=1.2,zorder=1)
    else:
        ax.plot([coords[u][0],coords[v][0]],[coords[u][1],coords[v][1]],ls=":",lw=1.0,color=GRAY,alpha=.8,zorder=0)
xx,yy=np.array([coords[b] for b in BUS_IDS]).T
sc=ax.scatter(xx,yy,c=[exposure[b] for b in BUS_IDS],cmap="viridis",vmin=0,vmax=1,s=32,edgecolor="white",lw=.4,zorder=3)
for b in (1,2,3,6,18,19,22,23,25,26,33):
    x,y=coords[b]
    offsets={1:(4,5),2:(-7,10),3:(-12,-13),6:(-3,8),18:(-6,8),19:(5,-4),22:(0,-13),23:(0,8),25:(0,8),26:(3,-8),33:(0,-13)}
    ax.annotate(str(b),(x,y),xytext=offsets[b],textcoords="offset points",ha="center",fontsize=8,color=INK)
ax.axvline(COASTLINE_LON,ls="--",lw=1,color=BLUE);ax.text(COASTLINE_LON-.002,23.57,"Coastline proxy",rotation=90,ha="right",va="top",fontsize=8,color=BLUE)
ax.set_xlim(120.115,120.465);ax.set_ylim(23.35,23.58)
ax.set_xlabel("Longitude (°E)");ax.set_ylabel("Latitude (°N)")
ax.grid(alpha=.17);ax.legend(handles=[Line2D([0],[0],color=INK,label="Active branch"),Line2D([0],[0],ls=":",color=GRAY,label="Normally-open tie")],loc="lower right",fontsize=8,frameon=False)
fig.colorbar(sc,ax=ax,fraction=.05,pad=.025,label="Coastal exposure")
panel(tl,"(b) Causal observation and target window")
empty(tl,(-10.5,7.4),(0,4.6))
tl.axvspan(-9.6,.25,ymin=.27,ymax=.69,color="#e7f0f5");tl.axvspan(.25,6.6,ymin=.27,ymax=.69,color="#faf0dc")
tl.plot([-9,6],[2.3,2.3],color=GRAY,lw=1.7)
for t in [-9,-6,-3,0,3,6]:
    col=BLUE if t<=0 else GOLD
    tl.scatter(t,2.3,s=95 if t==6 else 58,c=col,edgecolor="white",zorder=4,marker="D" if t==6 else "o")
    tl.text(t,1.90,f"{t:+d} h" if t else "0 h",ha="center",fontsize=10)
tl.text(-4.5,3.45,"Four observed samples",ha="center",color=BLUE,fontweight="bold")
tl.text(3.3,3.45,"Future interval",ha="center",color=GOLD,fontweight="bold")
tl.text(0,1.39,"Origin",ha="center",fontsize=10,fontweight="bold")
tl.text(6,1.39,"Proxy label",ha="center",fontsize=10,fontweight="bold",color=GOLD)
tl.text(-4.5,.64,"Inputs: wind, Δ wind, distance, exposure",ha="center",color=INK,fontsize=10)
tl.text(3.4,.26,"Future data used only for target",ha="center",color=GRAY,fontsize=9)
finish(fig,"fig01_benchmark")

# 2. Architecture; the graph path and A/B paths use angle data independently.
fig,ax=plt.subplots(figsize=(11,6.1));empty(ax,(0,12),(0,7.2))
box(ax,.35,6.15,11.3,.7,"Causal angle tensor: 33 buses × 4 observations × 4 features",color=INK,fc=LIGHT)
for x in (2.22,6.0,9.78):arr(ax,x,6.13,x,5.70)
box(ax,.4,4.64,3.64,1.0,"Classical STGNN","Temporal convolution → GAT\n→ BiLSTM → temporal attention",color=BLUE,fc="#edf6fa",fs=11)
box(ax,4.18,4.64,3.64,1.0,"Branch A: expectations","Four-qubit encoding per time\n16 features / bus",color=PURPLE,fc="#f1edf8",fs=11)
box(ax,7.96,4.64,3.64,1.0,"Branch B: topology kernels","Topology history → fidelity and\npolynomial maps (16 each)",color=TEAL,fc="#e8f4f1",fs=11)
for x in (2.22,6.0,9.78):arr(ax,x,4.60,x,4.08)
box(ax,.4,3.12,11.2,.9,"Adaptive residual fusion","h + gated A projection + gated mixture of B quantum and B polynomial projections",color=INK,fc=LIGHT)
arr(ax,4,3.08,3,2.55);arr(ax,8,3.08,9,2.55)
box(ax,.6,1.70,4.8,.8,"Frozen classical classifier","Point score and conventional CP reference",color=BLUE,fc="#edf6fa")
box(ax,6.6,1.70,4.8,.8,"Quantum measurement head (QCP)","Fit-only PCA, 4 qubits, shots and sets",color=PURPLE,fc="#f1edf8")
arr(ax,9,1.66,9,1.07)
box(ax,6.6,.13,4.8,.9,"CTQW (6 qubits)","Scenario edge cuts → transition graph\n→ topological component candidates",color=TEAL,fc="#e8f4f1")
ax.text(2.99,1.19,"Phase 15: matched model comparisons",ha="center",fontsize=10,color=GRAY)
ax.text(5.98,.03,"Phase 16: frozen backbone, CUDA-Q simulated quantum operations",ha="center",va="top",fontsize=9,color=GRAY)
finish(fig,"fig02_architecture")

# 3. Descriptor example on actual topology near Bus 6; schematic local view.
fig,(a,b)=plt.subplots(1,2,figsize=(10.8,3.9),gridspec_kw={"width_ratios":[1.05,1]},layout="constrained")
empty(a,(0,10),(0,8));panel(a,"(a) Rooted-tree neighborhoods")
positions={1:(1,6.4),2:(2.5,6.4),3:(4,6.4),4:(5.5,6.4),5:(7,6.4),6:(8.5,5.0),7:(6.2,3.3),18:(4,1.3),26:(9,3.3),33:(9,1.3)}
for u,v in [(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(6,26)]:
    x,y=positions[u];xx,yy=positions[v];a.plot([x,xx],[y,yy],color=INK,lw=1.4,zorder=1)
for u,v in [(7,18),(26,33)]:
    x,y=positions[u];xx,yy=positions[v];a.plot([x,xx],[y,yy],ls="--",color=GRAY,lw=1.4)
for n,(x,y) in positions.items():
    c=GOLD if n==6 else (BLUE if n<=5 else TEAL);a.scatter(x,y,s=360,c=c,edgecolor="white",zorder=4)
    a.text(x,y,str(n),ha="center",va="center",color="white",fontweight="bold",zorder=5)
a.text(4,7.2,"Ancestors",color=BLUE,ha="center",fontweight="bold")
a.text(7.3,4.95,"Focal bus",ha="right",va="center",color=GOLD,fontsize=10)
a.text(5.6,.5,"Descendants (dashed paths omit intermediate buses)",ha="center",color=TEAL,fontsize=9)
empty(b,(0,10),(0,8));panel(b,"(b) Four coordinates at each observed time")
for i,(label,detail,c) in enumerate([
    ("z₁: upstream wind","Inverse path-impedance-weighted ancestor mean",BLUE),
    ("z₂: downstream wind","Inverse path-impedance-weighted descendant mean",TEAL),
    ("z₃: directional contrast","(Parent wind − weighted child wind) / 2",PURPLE),
    ("z₄: static subtree extent","π (2 × descendant count / 32 − 1)",GOLD)]):
    box(b,.25,6.3-1.65*i,9.5,1.32,label,detail,color=c,fs=11)
finish(fig,"fig03_topology_descriptor")

# 4. Exact chronological circuit blocks (gates shown in execution order).
fig,(a,b)=plt.subplots(2,1,figsize=(11,7.0),layout="constrained")
def wires(ax,ylist,x1,x2):
    for j,y in enumerate(ylist):
        ax.hlines(y,x1,x2,lw=1,color=INK);ax.text(x1-.18,y,f"q{j}  |0⟩",ha="right",va="center",fontsize=10)
def gate(ax,x,y,s,w=.86,c=BLUE):
    ax.add_patch(Rectangle((x-w/2,y-.30),w,.60,facecolor="white",edgecolor=c,lw=1.2,zorder=3))
    ax.text(x,y,s,ha="center",va="center",fontsize=10,color=c,zorder=4)
def ctrl(ax,x,c,t,ys):
    ax.plot([x,x],[ys[c],ys[t]],color=PURPLE,lw=1.1,zorder=2)
    ax.scatter(x,ys[c],s=23,c=PURPLE,zorder=4)
    ax.scatter(x,ys[t],s=100,facecolors="white",edgecolors=PURPLE,zorder=3)
    ax.text(x,ys[t],"+",ha="center",va="center",color=PURPLE,fontsize=10,zorder=4)
def zz(ax,x,u,v,ys):
    ax.plot([x,x],[ys[u],ys[v]],color=TEAL,lw=1.2,zorder=2)
    for j in (u,v):
        ax.scatter(x,ys[j],s=105,c="white",edgecolors=TEAL,zorder=3)
        ax.text(x,ys[j],"Z",ha="center",va="center",fontsize=8,color=TEAL,zorder=4)
ys=[3.65,2.70,1.75,.80]
empty(a,(-.7,15.8),(0,5.1));panel(a,"(a) Branch A — time-local expectation circuit; repeat for each of four observations")
wires(a,ys,.35,15.35)
for j,y in enumerate(ys):
    gate(a,1.0,y,"RX(ϑ)",1.05);gate(a,2.65,y,"Euler",1.0,PURPLE)
for i in range(4):ctrl(a,3.7+i*.64,i,(i+1)%4,ys)
for j,y in enumerate(ys):
    gate(a,6.73,y,"RX(ϑ)",1.05);gate(a,8.40,y,"Euler",1.0,PURPLE)
for i in range(4):ctrl(a,9.50+i*.64,i,(i+2)%4,ys)
for j,y in enumerate(ys):gate(a,13.1,y,"⟨Z⟩",.92,PURPLE)
a.text(2.65,4.42,"Layer 1",ha="center",color=PURPLE,fontweight="bold")
a.text(8.40,4.42,"Layer 2 (reupload)",ha="center",color=PURPLE,fontweight="bold")
a.text(14.13,2.25,"4 values\nper time",ha="left",va="center",color=PURPLE,fontsize=10)
a.text(5.25,.08,"Ordered CNOT targets: +1 mod 4",ha="center",fontsize=9,color=GRAY)
a.text(10.5,.08,"Ordered CNOT targets: +2 mod 4",ha="center",fontsize=9,color=GRAY)

empty(b,(-.7,15.8),(0,5.1));panel(b,"(b) Branch B — topology-conditioned trajectory feature state")
wires(b,ys,.35,15.3)
for j,y in enumerate(ys):
    gate(b,1.35,y,"RY",.8,TEAL);gate(b,2.35,y,"RZ",.8,TEAL)
for k,(u,v) in enumerate([(0,1),(0,2),(0,3),(1,3)]):
    xx=3.55+k*1.16;zz(b,xx,u,v,ys);b.text(xx,4.37,f"RZZ({u},{v})",ha="center",fontsize=9,color=TEAL)
b.add_patch(Rectangle((.84,.34),6.90,3.88,fill=False,ec=GRAY,ls="--",lw=1))
b.text(4.25,.06,"Four chronological blocks; static wire q3 RY/RZ only at the first block",ha="center",fontsize=9,color=GRAY)
b.text(8.15,2.28,"⋯",ha="center",va="center",fontsize=25,color=INK)
b.add_patch(Rectangle((8.65,.35),2.20,3.87,facecolor="#e8f4f1",edgecolor=TEAL,zorder=3))
b.text(9.75,2.28,"State\n|ψ(z)⟩",ha="center",va="center",color=TEAL,fontweight="bold",fontsize=12,zorder=4)
b.text(13.04,2.47,"K(z,ℓ) = |⟨ψ(ℓ)|ψ(z)⟩|²",ha="center",fontsize=10,color=TEAL,fontweight="bold",bbox=dict(fc="white",ec="none"))
b.text(13.04,1.75,"16 fit-only landmarks",ha="center",fontsize=10,color=INK,bbox=dict(fc="white",ec="none"))
finish(fig,"fig04_circuits")

# 5. Quantum readout and conformal set pipeline (data partitions separate).
fig,ax=plt.subplots(figsize=(11,4.5));empty(ax,(0,12),(0,5.4))
box(ax,.35,4.28,3.4,.85,"Fit storms (61)","PCA and class density difference",color=BLUE,fs=11,fc="#edf6fa")
box(ax,4.28,4.28,3.4,.85,"Calibration storms (14)","Same measurement condition",color=GOLD,fs=11,fc="#faf0dc")
box(ax,8.23,4.28,3.4,.85,"Assessment storms (20 + 1)","One fixed snapshot per storm",color=TEAL,fs=11,fc="#e8f4f1")
arr(ax,2.05,4.25,2.05,3.72);arr(ax,5.98,4.25,5.98,3.72);arr(ax,9.93,4.25,9.93,3.72)
box(ax,.35,2.75,3.4,.92,"Fit quantum measurement","Rank-8 projector → readout U",color=PURPLE,fc="#f1edf8")
box(ax,4.28,2.75,3.4,.92,"Quantum shots → scores","1 − true-class frequency",color=PURPLE,fc="#f1edf8")
box(ax,8.23,2.75,3.4,.92,"Quantum shots → scores","1 − candidate-class frequency",color=PURPLE,fc="#f1edf8")
arr(ax,3.77,3.21,4.24,3.21,color=PURPLE)
# U is frozen for both calibration and test
ax.plot([2.05,2.05,9.93],[2.72,2.37,2.37],ls="--",color=PURPLE,lw=1.2);arr(ax,9.93,2.37,9.93,2.72,color=PURPLE,style="--")
ax.text(3.95,2.15,"Frozen fit-only readout",fontsize=9,color=PURPLE,ha="center")
arr(ax,5.98,2.73,5.98,1.65,color=GOLD)
box(ax,4.28,.75,3.4,.85,"Conformal quantile","Pooled-bus or storm maximum",color=GOLD,fc="#faf0dc")
arr(ax,7.72,1.17,8.19,1.17,color=GOLD);arr(ax,9.93,2.73,9.93,1.65)
box(ax,8.23,.75,3.4,.85,"Prediction set Γ","∅, {0}, {1}, or {0,1}",color=TEAL,fc="#e8f4f1")
ax.text(6,.2,"Quantum measurements on CUDA-Q; conformal ranking and set construction are classical.",ha="center",fontsize=10,color=GRAY)
finish(fig,"fig05_qcp")

# 6. CTQW bus-6 cut depiction using actual fixed topology (schematic topology).
fig,(a,b)=plt.subplots(1,2,figsize=(11.0,4.4),gridspec_kw={"width_ratios":[1.45,1]},layout="constrained")
panel(a,"(a) Bus 6 contingency: modeled removal of incident edges")
empty(a,(-.85,17.8),(-3.0,4.0))
pos={i:(i-1,0) for i in range(1,19)}
for j,n in enumerate(range(19,23)):pos[n]=(1+j,2)
for j,n in enumerate(range(23,26)):pos[n]=(2+j,3.3)
for j,n in enumerate(range(26,34)):pos[n]=(5+j,-2.1)
for u,v,r,x,k in BRANCHES:
    if k!="Fixed":continue
    c=RED if 6 in (u,v) else INK
    a.plot([pos[u][0],pos[v][0]],[pos[u][1],pos[v][1]],c=c,lw=1.2,ls="--" if c==RED else "-",zorder=1)
for n,(x,y) in pos.items():
    c=RED if n==6 else BLUE if n<=5 or 19<=n<=25 else PURPLE if 7<=n<=18 else TEAL
    a.scatter(x,y,s=130,c=c,edgecolor="white",lw=.3,zorder=3)
    a.text(x,y,str(n),color="white",ha="center",va="center",fontsize=7.1,fontweight="bold",zorder=4)
a.text(4.8,-.7,"cuts",color=RED,fontsize=9)
a.legend(handles=[Line2D([0],[0],marker="o",ls="",c=c,label=s) for c,s in
                  [(BLUE,"Root component"),(PURPLE,"Candidate A"),(TEAL,"Candidate B"),(RED,"Failed singleton")]],
         loc="lower center",bbox_to_anchor=(.5,-.07),ncol=2,fontsize=8,frameon=False)
panel(b,"(b) Six-qubit quantum walk")
empty(b,(0,10),(0,8))
box(b,.5,6.60,9,1.0,"Residual adjacency → H","64 basis states; 1–33 are bus IDs",color=BLUE)
arr(b,5,6.56,5,6.09)
box(b,.5,4.85,9,1.18,"Prepare |i⟩ and evolve","8 Trotter steps; two-level edge rotations",color=PURPLE,fc="#f1edf8")
arr(b,5,4.8,5,4.28)
box(b,.5,3.0,9,1.22,"Read transition probabilities","2,048 shots per start (33 starts)",color=PURPLE,fc="#f1edf8")
arr(b,5,2.95,5,2.43)
box(b,.5,1.05,9,1.32,"Threshold and find components","max(Pij,Pji) > 0.002\nTopological candidates only",color=TEAL,fc="#e8f4f1")
b.text(5,.36,"No power-flow or energized-island claim",ha="center",fontsize=9,color=GRAY)
finish(fig,"fig06_ctqw")
print(f"Generated 6 figure pairs in {OUT}")
