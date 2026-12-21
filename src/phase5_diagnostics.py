"""Training-only diagnostics for the fixed four-qubit Phase 4 feature maps.

The independent small-state simulator is a numerical cross-check and permits
fold-local landmark refits without an additional CUDA-Q extraction. It is
not a timing, hardware, quantum-noise or quantum advantage experiment.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase4_features import fidelity_features, rbf_features, rows_of, select_landmarks

# Computational basis, wire 0 on the most significant bit, as in PennyLane.
BASIS = np.arange(16)
BITS = ((BASIS[:, None] >> np.arange(3,-1,-1)) & 1).astype(np.int64)
Z = 1 - 2*BITS
ZZ_RING = Z * np.roll(Z, -1, axis=1)
PROBES = ("raw", "angle", "a", "b", "a_b", "rbf", "angle_a",
          "angle_b", "angle_a_b", "angle_rbf", "angle_a_rbf", "cos", "angle_cos", "angle_cos_rbf")


def validate_config(cfg):
    expected = {"schema_version":1,"phase":"5A","seeds":[42,43,44],"folds":4,
                "fold_seed":42,"geometry_max_unique_rows":2048,"geometry_pairs":8192,
                "jacobian_max_rows":512,"jacobian_step_rad":1e-4,"knn_k":5,
                "cache_parity_atol":1e-5,"probe_C":1.0,"ridge_alpha":1.0,"noise":"none"}
    if cfg != expected: raise ValueError("Unsupported Phase 5A diagnostic protocol.")
    return cfg


def _angles(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite four-angle rows.")
    return x


def _rz(t):
    return np.diag([np.exp(-.5j*t),np.exp(.5j*t)])


def _ry(t):
    c,s=np.cos(t/2),np.sin(t/2)
    return np.array([[c,-s],[s,c]],dtype=np.complex128)


def _single_gate(state, gate, wire):
    zero=np.flatnonzero(BITS[:,wire]==0); one=zero^(1<<(3-wire))
    a,b=state[:,zero],state[:,one]
    out=state.copy()
    out[:,zero]=gate[0,0]*a+gate[0,1]*b
    out[:,one]=gate[1,0]*a+gate[1,1]*b
    return out


def _fixed_transform(weights):
    w=np.asarray(weights,dtype=np.float64)
    if w.shape!=(2,4,3) or not np.isfinite(w).all():
        raise ValueError("Expected exact two-layer Phase 4 circuit weights.")
    # Rows are output states of each input basis state; multiply input row
    # by this matrix after RX embedding. CNOT is its own inverse.
    out=np.eye(16,dtype=np.complex128)
    for layer in range(2):
        for wire,(a,b,c) in enumerate(w[layer]):
            out=_single_gate(out,_rz(c)@_ry(b)@_rz(a),wire)
        for wire in range(4):
            target=(wire+layer+1)%4
            permutation=BASIS^(BITS[:,wire] << (3-target))
            out=out[:,permutation]
    return out


def expectation_exact(x, weights):
    """Independent analytic RX product state + fixed Rot/CNOT unitary."""
    x=_angles(x); transform=_fixed_transform(weights)
    psi=np.ones((len(x),16),dtype=np.complex128)
    for i in range(4):
        psi*=np.where(BITS[None,:,i]==1,-1j*np.sin(x[:,i,None]/2),np.cos(x[:,i,None]/2))
    p=np.abs(psi@transform)**2
    if not np.allclose(p.sum(axis=1),1,atol=1e-10,rtol=0):
        raise ValueError("Expectation simulator state norm failure.")
    return np.clip(p@Z,-1,1)


def fidelity_state_exact(x):
    """H, RZ(2*x) and four commuting ZZ phase rotations in ring order."""
    x=_angles(x)
    phase=x@Z.T+((np.pi-x)*(np.pi-np.roll(x,-1,axis=1)))@ZZ_RING.T
    return np.exp(-1j*phase)/4


def exact_features(x, weights, landmarks, mean, scale):
    return {"a":expectation_exact(x,weights),
            "b":fidelity_features(fidelity_state_exact(x),fidelity_state_exact(landmarks)),
            "rbf":rbf_features(x,landmarks,mean,scale)}


def verify_cache(train, cached, seed, atol):
    """Check every training node/time row, not just parity on a tiny sample."""
    rows=rows_of(train.X_angle)
    unique,inv=np.unique(rows,axis=0,return_inverse=True);inv=inv.reshape(-1)
    weights=np.random.RandomState(seed).standard_normal((2,4,3))
    ids,landmarks=select_landmarks(train.X_angle,seed,8)
    scaler=StandardScaler().fit(rows)
    truth=exact_features(unique,weights,landmarks,scaler.mean_,scaler.scale_)
    result={}
    for name,width in (("a",4),("b",8),("rbf",8)):
        source=np.asarray(cached[name])
        if source.shape!=(*train.X_angle.shape[:-1],width) or not np.isfinite(source).all():
            raise ValueError(f"Invalid Phase 4 training cache for {name}.")
        err=np.abs(truth[name][inv]-source.reshape(-1,width))
        result[name]={"max_abs_error":float(err.max()),"mean_abs_error":float(err.mean()),
                      "fraction_above_tolerance":float((err>atol).mean()),"tolerance":atol}
        if err.max()>atol:
            raise RuntimeError(f"Seed {seed} independent full-training cache verification failed for {name}: max error {err.max():.8g} > {atol}")
    return {"rows":len(rows),"unique_rows":len(unique),"branch_errors":result,"passed":True,
            "weights":weights,"landmarks":landmarks,"landmark_indices":ids,"mean":scaler.mean_,"scale":scaler.scale_}


def angle_audit(train,bounds,feature_names):
    raw=rows_of(train.X_raw);angle=rows_of(train.X_angle)
    result=[]
    for i,(lo,hi) in enumerate(bounds):
        a,b=raw[:,i],angle[:,i]
        result.append({"feature":feature_names[i],"rows":len(a),"physical_min":float(a.min()),
                       "physical_max":float(a.max()),"below_bound_fraction":float((a<lo).mean()),
                       "above_bound_fraction":float((a>hi).mean()),
                       "angle_minus_pi_fraction":float(np.isclose(b,-np.pi,atol=1e-6,rtol=0).mean()),
                       "angle_plus_pi_fraction":float(np.isclose(b,np.pi,atol=1e-6,rtol=0).mean()),
                       "unique_physical":int(len(np.unique(a))),"unique_angles":int(len(np.unique(b)))})
    return result


def distribution_rows(name,x):
    x=np.asarray(x)
    rows=[]
    for i in range(x.shape[1]):
        c=x[:,i];q=np.quantile(c,[0,.01,.25,.5,.75,.99,1])
        rows.append({"representation":name,"channel":i,"mean":float(c.mean()),"std":float(c.std()),
                     **dict(zip(("min","p01","p25","median","p75","p99","max"),map(float,q))),
                     "unique_float_values":int(len(np.unique(c)))})
    return rows


def _safe_spearman(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0: return None
    x=float(spearmanr(a,b).statistic)
    return x if np.isfinite(x) else None


def geometry_diagnostics(sample, features, cfg, seed):
    """Distances after channel standardization; near ties are empirical, not exact aliases."""
    n=len(sample)
    if n<2: raise ValueError("Need at least two distinct training rows.")
    rng=np.random.default_rng(seed+30000)
    i=rng.integers(0,n,size=cfg["geometry_pairs"])
    j=(i+rng.integers(1,n,size=len(i)))%n
    k=min(cfg["knn_k"],n-1)
    ref=StandardScaler().fit_transform(sample)
    refdist=np.linalg.norm(ref[i]-ref[j],axis=1)
    refnb=NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(return_distance=False)
    # Standardized output distance, per sqrt(width), to compare collision scale.
    # Define a near-collision as <= 0.001 times the median feature pair
    # distance AND angle pair distance >= median; this is a sampled proxy.
    result=[]
    for name,x in {"angle":sample,**features}.items():
        x=np.asarray(x,dtype=np.float64)
        scaled=StandardScaler().fit_transform(x)
        d=np.linalg.norm(scaled[i]-scaled[j],axis=1)/np.sqrt(x.shape[1])
        nb=NearestNeighbors(n_neighbors=k).fit(scaled).kneighbors(return_distance=False)
        eig=np.linalg.svd(scaled,compute_uv=False)**2
        rank=float(eig.sum()**2/(eig@eig)) if eig@eig>0 else 0.
        mid=float(np.median(d))
        result.append({"representation":name,"sample_unique_angle_rows":n,"sample_pairs":len(i),
                       "width":x.shape[1],"distance_spearman":_safe_spearman(refdist,d),
                       "knn_overlap_fraction":float(np.mean([len(set(a)&set(b))/k for a,b in zip(refnb,nb)])),
                       "effective_rank_participation":rank,"exact_duplicate_output_rows":int(n-len(np.unique(x,axis=0))),
                       "pair_distance_p05":float(np.quantile(d,.05)),"pair_distance_median":mid,
                       "pair_distance_p95":float(np.quantile(d,.95)),
                       "near_collision_pair_fraction":float(((d<=.001*mid)&(refdist>=np.median(refdist))).mean())})
    return result


def sensitivity_diagnostics(sample, weights, landmarks, mean, scale, cfg):
    """Numerical Jacobian w.r.t. radians and structural endpoint alias tests."""
    x=sample[:cfg["jacobian_max_rows"]].copy()
    h=cfg["jacobian_step_rad"]
    jac={k:[] for k in ("a","b","rbf")}; endpoint=[]
    for j in range(4):
        lo=x.copy();hi=x.copy();lo[:,j]-=h;hi[:,j]+=h
        f1=exact_features(lo,weights,landmarks,mean,scale)
        f2=exact_features(hi,weights,landmarks,mean,scale)
        lo[:,j]=-np.pi;hi[:,j]=np.pi
        m=exact_features(lo,weights,landmarks,mean,scale)
        p=exact_features(hi,weights,landmarks,mean,scale)
        for k in jac:
            jac[k].append((f2[k]-f1[k])/(2*h))
            d=np.linalg.norm(m[k]-p[k],axis=1)/np.sqrt(m[k].shape[1])
            endpoint.append({"representation":k,"input_index":j,"rows":len(x),
                             "endpoint_rms_difference_median":float(np.median(d)),
                             "endpoint_rms_difference_max":float(d.max())})
    sensitivity=[]; rank=[]
    for name,parts in jac.items():
        a=np.stack(parts,axis=-1)  # rows, channels, inputs
        n=np.linalg.norm(a,axis=1)/np.sqrt(a.shape[1])
        for j in range(4):
            sensitivity.append({"representation":name,"input_index":j,"rows":len(x),
                                "jacobian_rms_median_per_rad":float(np.median(n[:,j])),
                                "jacobian_rms_p05_per_rad":float(np.quantile(n[:,j],.05)),
                                "jacobian_rms_p95_per_rad":float(np.quantile(n[:,j],.95))})
        sv=np.linalg.svd(a,compute_uv=False)
        relative=sv[:,-1]/np.maximum(sv[:,0],1e-15)
        rank.append({"representation":name,"median_smallest_over_largest_singular":float(np.median(relative)),
                     "fraction_locally_ill_conditioned_ratio_lt_1e_3":float((relative<1e-3).mean())})
    return sensitivity,endpoint,rank


def landmark_diagnostics(rows, landmarks, mean, scale):
    r=(rows-mean)/scale;l=(landmarks-mean)/scale
    d=np.linalg.norm(r[:,None,:]-l[None,:,:],axis=-1).min(axis=1)
    b=fidelity_features(fidelity_state_exact(rows),fidelity_state_exact(landmarks)).max(axis=1)
    return {"training_rows":len(rows),"landmarks":len(landmarks),
            "nearest_landmark_standardized_distance_median":float(np.median(d)),
            "nearest_landmark_standardized_distance_p95":float(np.quantile(d,.95)),
            "maximum_fidelity_median":float(np.median(b)),
            "maximum_fidelity_p05":float(np.quantile(b,.05)),
            "landmark_angles_min":landmarks.min(0).tolist(),"landmark_angles_max":landmarks.max(0).tolist(),
            "training_angles_min":rows.min(0).tolist(),"training_angles_max":rows.max(0).tolist()}


def group_folds(train,cfg):
    """Label-aware stratification within TRAIN only, grouping entire storms."""
    if len(set(train.storm_id))<cfg["folds"]: raise ValueError("Not enough training storms.")
    labels=train.y.ravel()
    # Split on individual bus rows to stratify class support, then recover
    # snapshot indices. Every bus/time in a storm stays in the same fold.
    groups=np.repeat(train.storm_id,train.y.shape[1])
    snapshots=np.repeat(np.arange(len(train.y)),train.y.shape[1])
    splitter=StratifiedGroupKFold(n_splits=cfg["folds"],shuffle=True,random_state=cfg["fold_seed"])
    folds=[]
    for tr,te in splitter.split(np.zeros(len(labels)),labels,groups):
        a,b=np.unique(snapshots[tr]),np.unique(snapshots[te])
        if set(train.storm_id[a])&set(train.storm_id[b]) or len(np.unique(train.y[a]))!=2 or len(np.unique(train.y[b]))!=2:
            raise ValueError("Grouped probe fold lacks both classes or leaks storms.")
        folds.append((a,b))
    if not np.array_equal(np.sort(np.concatenate([b for _,b in folds])),np.arange(len(train.y))):
        raise ValueError("Training folds do not partition snapshots exactly once.")
    return folds


def fold_features(train, a, b, weights, seed):
    """Landmarks and RBF preprocessing refit on inner-fold training only."""
    tx,vx=train.X_angle[a],train.X_angle[b]
    _,landmarks=select_landmarks(tx,seed,8)
    scaler=StandardScaler().fit(rows_of(tx))
    def extract(x,raw):
        rows=rows_of(x)
        f=exact_features(rows,weights,landmarks,scaler.mean_,scaler.scale_)
        f={k:c.reshape(*x.shape[:-1],c.shape[-1]) for k,c in f.items()}
        f["cos"]=np.cos(x)
        def cat(*names): return np.concatenate([f[k] if k!="angle" else x for k in names],axis=-1)
        return {"raw":raw,"angle":x,**f,"a_b":cat("a","b"),"angle_a":cat("angle","a"),
                "angle_b":cat("angle","b"),"angle_a_b":cat("angle","a","b"),
                "angle_rbf":cat("angle","rbf"),"angle_a_rbf":cat("angle","a","rbf"),
                "angle_cos":cat("angle","cos"),"angle_cos_rbf":cat("angle","cos","rbf")}
    return extract(tx,train.X_raw[a]),extract(vx,train.X_raw[b]),landmarks


def run_probes(train,folds,weights,cfg,seed,threads=2,progress=None):
    """Fixed, non-optimized linear classification and reconstruction probes."""
    rows=[]; decode=[]; fold_evidence=[]
    for k,(a,b) in enumerate(folds):
        with threadpool_limits(limits=threads):
            tr,va,landmarks=fold_features(train,a,b,weights,seed)
            yt,yv=train.y[a].ravel(),train.y[b].ravel()
            fold_evidence.append({"fold":k,"train_storms":int(len(set(train.storm_id[a]))),
                 "assessment_storms":int(len(set(train.storm_id[b]))),"train_labels":len(yt),"assessment_labels":len(yv),
                 "train_positive":int(yt.sum()),"assessment_positive":int(yv.sum()),
                 "storm_overlap":False,"assessment_storm_ids":sorted(set(map(str,train.storm_id[b]))),
                 "landmarks":landmarks.tolist()})
            for name in PROBES:
                x,v=tr[name],va[name]
                x=x.reshape(len(yt),-1);v=v.reshape(len(yv),-1)
                model=make_pipeline(StandardScaler(),LogisticRegression(C=cfg["probe_C"],class_weight="balanced",
                                    max_iter=1000,solver="lbfgs",random_state=seed))
                model.fit(x,yt);score=model.decision_function(v)
                rows.append({"seed":seed,"fold":k,"representation":name,"features_per_bus_window":x.shape[1],
                             "assessment_labels":len(yv),"assessment_positive":int(yv.sum()),
                             "AP":float(average_precision_score(yv,score)),"AUROC":float(roc_auc_score(yv,score))})
            for name in ("a","b","rbf"):
                x=tr[name].reshape(-1,tr[name].shape[-1]);v=va[name].reshape(-1,va[name].shape[-1])
                ytr=rows_of(tr["angle"]);yv=rows_of(va["angle"])
                model=make_pipeline(StandardScaler(),Ridge(alpha=cfg["ridge_alpha"]));model.fit(x,ytr)
                pred=model.predict(v)
                for j in range(4):
                    # Constant assessment coordinates have no meaningful R2.
                    r2=float(r2_score(yv[:,j],pred[:,j])) if np.ptp(yv[:,j])>0 else None
                    decode.append({"seed":seed,"fold":k,"representation":name,"input_index":j,
                                   "mae_rad":float(np.abs(yv[:,j]-pred[:,j]).mean()),"r2":r2})
        if progress: progress(seed,k)
    return rows,decode,fold_evidence
