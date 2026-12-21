"""Bounded four-qubit ideal circuit screening; only original TRAIN storm folds.

NumPy exact four-qubit simulation for a cheap, deterministic screen. It is
not CUDA-Q timing or device evidence. Shortlisted circuits are tested
separately against PennyLane and CUDA-Q before any graph experiments.
"""
from __future__ import annotations

import warnings
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import average_precision_score,roc_auc_score,r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase4_features import rows_of,fidelity_features
from src.phase5_diagnostics import BASIS,BITS,Z,ZZ_RING,_single_gate,_rz,_ry,geometry_diagnostics

EXPECTED={"schema_version":1,"phase":"5B","seeds":[42,43,44],"spans":["half","full"],
          "axes":["RX","RY"],"a_variants":["d1","d2","d2_reupload"],
          "a_controls":["cos","sin","shift_cos","tanh","mix_cos","mix_sin","mix_tanh"],
          "zz_scales":[0.0,.1,.25,.5],"landmark_strategies":["random","coverage"],
          "initial_landmarks":8,"refined_landmarks":[16,32],
          "rbf_gammas":[.03125,.0625,.125,.25,.5,1.,2.,4.],
          "refine_top_per_b_family":2,"probe_C":1.,"max_iter":1000,
          "ridge_alpha":1.,"parity_rows":12,"parity_atol":1e-5,"noise":"none"}


def validate_config(cfg):
    if cfg!=EXPECTED: raise ValueError("Unsupported fixed Phase 5B protocol.")
    return cfg


def normalized_angles(rows,span):
    x=np.asarray(rows,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite four-column original angles.")
    t=(x+np.pi)/(2*np.pi)
    if np.any(t < -1e-6) or np.any(t > 1+1e-6):
        raise ValueError("Angle falls outside frozen Phase 2 range.")
    if span not in ("half","full"):raise ValueError("Unknown angle span.")
    t=np.clip(t,0,1)
    return t*(np.pi/2 if span=="half" else np.pi),2*t-1


def _product(theta,axis):
    if axis not in ("RX","RY"):raise ValueError("Unknown encoding axis.")
    p=np.ones((len(theta),16),dtype=np.complex128)
    fac=-1j if axis=="RX" else 1.
    for i in range(4):
        p*=np.where(BITS[None,:,i]==1,fac*np.sin(theta[:,i,None]/2),np.cos(theta[:,i,None]/2))
    return p


def _reupload(p,theta,axis):
    out=p.copy()
    for wire in range(4):
        zero=np.flatnonzero(BITS[:,wire]==0);one=zero^(1<<(3-wire))
        a,b=out[:,zero],out[:,one]
        c=np.cos(theta[:,wire,None]/2);s=np.sin(theta[:,wire,None]/2)
        out[:,zero]=c*a+(-1j if axis=="RX" else -1)*s*b
        out[:,one]=(-1j if axis=="RX" else 1)*s*a+c*b
    return out


def _layer_matrix(weights,layer):
    p=np.eye(16,dtype=np.complex128)
    for i,(a,b,c) in enumerate(weights[layer]):
        p=_single_gate(p,_rz(c)@_ry(b)@_rz(a),i)
    for i in range(4):
        j=(i+layer+1)%4
        p=p[:,BASIS^(BITS[:,i]<<(3-j))]
    return p


def a_exact(rows,candidate,seed):
    """RX/RY product encoding, 0/1/2 layers, optional second data upload."""
    theta,_=normalized_angles(rows,candidate["span"])
    depth=candidate["depth"];axis=candidate["axis"];reupload=candidate["reupload"]
    if depth not in (0,1,2) or (reupload and depth!=2):raise ValueError("Invalid A circuit.")
    if depth==0:return np.cos(theta) # exact nonentangling Z expectation
    weights=np.random.RandomState(seed).standard_normal((2,4,3))
    p=_product(theta,axis)
    for layer in range(depth):
        if layer and reupload:p=_reupload(p,theta,axis)
        p=p@_layer_matrix(weights,layer)
    norm=np.abs(p)**2
    if not np.allclose(norm.sum(1),1,atol=1e-10,rtol=0):raise RuntimeError("A state norm mismatch.")
    return np.clip(norm@Z,-1,1)


def b_state(rows,candidate):
    """RY product state then centered, scaled commuting ring ZZ phases."""
    theta,u=normalized_angles(rows,candidate["span"])
    lam=float(candidate["coupling"])
    phase=lam*(u*np.roll(u,-1,axis=1))@ZZ_RING.T
    return _product(theta,"RY")*np.exp(-1j*phase)


def product_kernel(rows,landmarks,span):
    """Exact classical closed form for the zero-interaction B kernel."""
    x,_=normalized_angles(rows,span);l,_=normalized_angles(landmarks,span)
    return np.prod(np.cos((x[:,None,:]-l[None,:,:])/2)**2,axis=-1)


def classical_a(rows,candidate,seed):
    q,_=normalized_angles(rows,candidate["span"])
    kind=candidate["kind"]
    if kind=="cos":return np.cos(q)
    if kind=="sin":return np.sin(q)
    if kind=="shift_cos":return np.cos(q+np.pi/4)
    if kind=="tanh":return np.tanh(q-(np.pi/4 if candidate["span"]=="half" else np.pi/2))
    rng=np.random.RandomState(seed);w=rng.standard_normal((4,4))/2;b=rng.uniform(-np.pi,np.pi,4)
    z=q@w+b
    return {"mix_cos":np.cos,"mix_sin":np.sin,"mix_tanh":np.tanh}[kind](z)


def candidate_id(c):
    f=c["family"]
    if f=="baseline":return c["kind"]
    if f=="a_quantum":return f"aq_{c['span']}_{c['axis'].lower()}_d{c['depth']}"+("_reupload" if c["reupload"] else "")
    if f=="a_control":return f"ac_{c['span']}_{c['kind']}"
    if f=="b_quantum":return f"bq_{c['span']}_zz{c['coupling']:g}_{c['strategy']}_l{c['landmarks']}"
    if f=="b_control":return f"bc_gamma{c['gamma']:g}_{c['strategy']}_l{c['landmarks']}"
    raise ValueError("Unknown candidate family.")


def record(c):return {**c,"id":candidate_id(c)}


def initial_grid(cfg):
    out=[record({"family":"baseline","kind":k}) for k in ("raw","angle")]
    for span in cfg["spans"]:
        # RX and RY without entanglement have identical Z expectations;
        # evaluate exactly once, and explicitly retain the classical cosine.
        out.append(record({"family":"a_quantum","span":span,"axis":"RY","depth":0,"reupload":False}))
        for axis in cfg["axes"]:
            for depth,up in ((1,False),(2,False),(2,True)):
                out.append(record({"family":"a_quantum","span":span,"axis":axis,"depth":depth,"reupload":up}))
        for kind in cfg["a_controls"]:out.append(record({"family":"a_control","span":span,"kind":kind}))
        for lam in cfg["zz_scales"]:
            for strategy in cfg["landmark_strategies"]:
                out.append(record({"family":"b_quantum","span":span,"coupling":lam,"strategy":strategy,"landmarks":cfg["initial_landmarks"]}))
    for gamma in cfg["rbf_gammas"]:
        for strategy in cfg["landmark_strategies"]:
            out.append(record({"family":"b_control","gamma":gamma,"strategy":strategy,"landmarks":cfg["initial_landmarks"]}))
    if len({x["id"] for x in out})!=len(out):raise RuntimeError("Duplicate initial candidates.")
    return out


def ranked(candidates,rows,cfg):
    expected={(s,f) for s in cfg["seeds"] for f in range(4)}
    summaries=[]
    for c in candidates:
        r=[v for v in rows if v["candidate_id"]==c["id"]]
        keys={(v["seed"],v["fold"]) for v in r}
        if keys!=expected or len(r)!=len(expected):raise RuntimeError("Incomplete or duplicate trial records.")
        passed=[v for v in r if v["status"]=="ok"]
        s={**c,"completed_fits":len(passed),"expected_fits":len(expected),"failed_fits":len(r)-len(passed),"eligible":len(passed)==len(expected)}
        if s["eligible"]:
            means=[np.mean([v["AP"] for v in passed if v["seed"]==seed]) for seed in cfg["seeds"]]
            s.update(mean_fold_AP=float(np.mean(means)),seed_sd_fold_AP=float(np.std(means,ddof=1)),
                     mean_fold_AUROC=float(np.mean([v["AUROC"] for v in passed])))
        else:s.update(mean_fold_AP=None,seed_sd_fold_AP=None,mean_fold_AUROC=None)
        summaries.append(s)
    return sorted(summaries,key=lambda s:(not s["eligible"],-(s["mean_fold_AP"] or 0),-(s["mean_fold_AUROC"] or 0),s["id"]))


def refinements(ranking,cfg):
    out=[]
    for family in ("b_quantum","b_control"):
        top=[x for x in ranking if x["family"]==family and x["eligible"]][:cfg["refine_top_per_b_family"]]
        if len(top)!=cfg["refine_top_per_b_family"]:raise RuntimeError("Too few complete initial candidates for matched refinement.")
        for c in top:
            keys=("family","strategy","span","coupling") if family=="b_quantum" else ("family","strategy","gamma")
            for n in cfg["refined_landmarks"]:out.append(record({**{k:c[k] for k in keys},"landmarks":n}))
    return out


def select_banks(rows,train_ids,seed,count=32):
    """Nested actual unique training rows; coverage uses fold-fit standardization."""
    x=rows[train_ids];unique,first=np.unique(x,axis=0,return_index=True);ids=train_ids[first]
    if len(unique)<count:raise ValueError("Not enough distinct fold-training landmark rows.")
    scaler=StandardScaler().fit(x);scaled=scaler.transform(unique)
    rng=np.random.default_rng(seed)
    random=ids[rng.permutation(len(unique))[:count]]
    # Start at observed point nearest the fold centroid; greedily maximize
    # distance to the selected set. Deterministic ties in lexicographic order.
    selected=[];d=np.linalg.norm(scaled,axis=1);i=int(np.argmin(d));nearest=np.full(len(unique),np.inf)
    for _ in range(count):
        selected.append(i);nearest=np.minimum(nearest,np.sum((scaled-scaled[i])**2,axis=1))
        nearest[selected]=-np.inf
        i=int(np.argmax(nearest))
    return {"random":random,"coverage":ids[selected]},scaler


def rbf_match(rows,landmarks,scaler,gamma):
    a=scaler.transform(rows);b=scaler.transform(landmarks)
    d=np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T,0)
    return np.exp(-gamma*d)


class FeatureScreen:
    def __init__(self,train,folds,cfg):
        self.train=train;self.folds=folds;self.cfg=cfg;self.rows=rows_of(train.X_angle)
        self.raw=rows_of(train.X_raw);self.ids=np.arange(len(self.rows)).reshape(train.X_angle.shape[:-1])
        self.bcache={};self.acache={};self.bank_cache={}
        self.fold_rows=[(self.ids[a].ravel(),self.ids[b].ravel()) for a,b in folds]

    def fold_banks(self,seed,fold):
        key=(seed,fold)
        if key not in self.bank_cache:
            i,_=self.fold_rows[fold]
            self.bank_cache[key]=select_banks(self.rows,i,seed,max(self.cfg["refined_landmarks"]))
        return self.bank_cache[key]

    def features(self,c,seed,fold):
        f=c["family"];i,j=self.fold_rows[fold]
        if f in ("baseline","a_quantum","a_control"):
            key=(seed,c["id"])
            if f=="baseline":a=self.raw if c["kind"]=="raw" else self.rows
            else:
                if key not in self.acache:self.acache[key]=(a_exact if f=="a_quantum" else classical_a)(self.rows,c,seed)
                a=self.acache[key]
            return a[i],a[j]
        banks,scaler=self.fold_banks(seed,fold);l=banks[c["strategy"]][:c["landmarks"]]
        if f=="b_quantum":
            key=(c["span"],c["coupling"])
            if key not in self.bcache:self.bcache[key]=b_state(self.rows,c)
            states=self.bcache[key]
            return fidelity_features(states[i],states[l]),fidelity_features(states[j],states[l])
        if f=="b_control":
            return rbf_match(self.rows[i],self.rows[l],scaler,c["gamma"]),rbf_match(self.rows[j],self.rows[l],scaler,c["gamma"])
        raise ValueError("Unknown feature candidate.")

    def trial(self,c,seed,fold,stage):
        a,b=self.folds[fold];y=self.train.y[a].ravel();v=self.train.y[b].ravel()
        r={"candidate_id":c["id"],"family":c["family"],"seed":seed,"fold":fold,"stage":stage,
           "assessment_labels":len(v),"assessment_positive":int(v.sum())}
        try:
            start=perf_counter();x,z=self.features(c,seed,fold)
            x=x.reshape(len(y),-1);z=z.reshape(len(v),-1)
            r["feature_width_per_window"]=x.shape[1]
            model=make_pipeline(StandardScaler(),LogisticRegression(C=self.cfg["probe_C"],class_weight="balanced",
                    max_iter=self.cfg["max_iter"],solver="lbfgs",random_state=seed))
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                model.fit(x,y)
            score=model.decision_function(z)
            if not np.isfinite(score).all():raise ValueError("Nonfinite prediction score.")
            r.update(status="ok",AP=float(average_precision_score(v,score)),AUROC=float(roc_auc_score(v,score)),elapsed_seconds=perf_counter()-start,error=None)
        except (ValueError,RuntimeError,FloatingPointError,ConvergenceWarning) as exc:
            r.update(status="failed",AP=None,AUROC=None,elapsed_seconds=None,error=f"{type(exc).__name__}: {exc}")
        return r

    def stage(self,candidates,stage,progress):
        rows=[]
        for seed in self.cfg["seeds"]:
            for k in range(len(self.folds)):
                for c in candidates:rows.append(self.trial(c,seed,k,stage))
                if progress:progress(stage,seed,k,len(candidates),sum(x["status"]!="ok" for x in rows))
            self.acache.clear()
        return rows

    def diagnostics(self,candidates,diag_cfg):
        output=[];geo=[]
        # All geometry is computed on identical sampled assessment rows
        # inside each training fold, with each bank refit on its fit storms.
        for seed in self.cfg["seeds"]:
            for k,(a,b) in enumerate(self.folds):
                _,ids=self.fold_rows[k];r=self.rows[ids]
                for c in candidates:
                    x,z=self.features(c,seed,k)
                    y=self.rows[self.fold_rows[k][0]]
                    model=make_pipeline(StandardScaler(),Ridge(alpha=self.cfg["ridge_alpha"]))
                    model.fit(x,y);p=model.predict(z)
                    for j in range(4):
                        output.append({"candidate_id":c["id"],"seed":seed,"fold":k,"input_index":j,
                            "mae_rad":float(np.abs(r[:,j]-p[:,j]).mean()),
                            "r2":float(r2_score(r[:,j],p[:,j])) if np.ptp(r[:,j]) else None})
                    _,first=np.unique(r,axis=0,return_index=True)
                    choose=first[np.random.default_rng(diag_cfg["fold_seed"]+20000+k).choice(len(first),
                        size=min(len(first),diag_cfg["geometry_max_unique_rows"]),replace=False)]
                    g=geometry_diagnostics(r[choose],{c["id"]:z[choose]},diag_cfg,seed)
                    geo.extend({"seed":seed,"fold":k,**v} for v in g if v["representation"]==c["id"])
            self.acache.clear()
        return output,geo


def shortlist(ranking,candidates):
    ids={c["id"]:c for c in candidates};out={}
    for family in ("a_quantum","a_control","b_quantum","b_control"):
        eligible=[x for x in ranking if x["family"]==family and x["eligible"]]
        if not eligible:raise RuntimeError(f"No complete candidates in {family}")
        out[family]=ids[eligible[0]["id"]]
        # Retain best entangling option even if a separable mathematical
        # control wins. No claim of benefit or automatic deployment.
        if family=="a_quantum":ent=[x for x in eligible if x["depth"]>0]
        elif family=="b_quantum":ent=[x for x in eligible if x["coupling"]>0]
        else:continue
        if not ent:raise RuntimeError(f"No complete interaction candidate in {family}")
        out[family+"_interaction"]=ids[ent[0]["id"]]
    return out


def run_screen(train,folds,cfg,diag_cfg,threads,progress=None):
    with threadpool_limits(limits=threads):
        s=FeatureScreen(train,folds,cfg);initial=initial_grid(cfg)
        r1=s.stage(initial,"initial",progress);rank1=ranked(initial,r1,cfg)
        errors=[]
        try:refine=refinements(rank1,cfg)
        except RuntimeError as exc:refine=[];errors.append(str(exc))
        r2=s.stage(refine,"landmark_refinement",progress) if refine else []
        allc=initial+refine;rows=r1+r2;ranking=ranked(allc,rows,cfg)
        try:chosen=shortlist(ranking,allc)
        except RuntimeError as exc:chosen={};errors.append(str(exc))
        unique=list({c["id"]:c for c in chosen.values()}.values())
        try:reconstruction,geometry=s.diagnostics(unique,diag_cfg)
        except (ValueError,RuntimeError,FloatingPointError) as exc:reconstruction,geometry=[],[];errors.append(f"Shortlist diagnostics: {exc}")
        evidence=[]
        for seed in cfg["seeds"]:
            for k,(a,b) in enumerate(folds):
                banks,scaler=s.fold_banks(seed,k)
                evidence.append({"seed":seed,"fold":k,"assessment_storm_ids":sorted(set(map(str,train.storm_id[b]))),
                    "overlap":bool(set(train.storm_id[a])&set(train.storm_id[b])),"bank_row_indices":{q:v.tolist() for q,v in banks.items()},
                    "train_angle_mean":scaler.mean_.tolist(),"train_angle_scale":scaler.scale_.tolist()})
    return {"candidates":allc,"initial_count":len(initial),"refinement_count":len(refine),
            "rows":rows,"ranking":ranking,"shortlist":chosen,"reconstruction":reconstruction,
            "geometry":geometry,"fold_evidence":evidence,"screen_errors":errors}
