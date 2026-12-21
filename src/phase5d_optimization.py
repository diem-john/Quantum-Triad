"""Training-storm-only CGWO/exact mask audit and equal-budget graph optimization."""
from __future__ import annotations
from itertools import product
from time import perf_counter
import copy

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.classical_baselines import Partition
from src.phase4_features import rows_of
from src.phase2_data import FEATURE_NAMES
from src.phase5b_screen import a_exact, classical_a, select_banks, rbf_match
from src.phase5c_features import A, SINE, RBF32, SEEDS
from src.validation_audit import chaos, proxy_rows

MODELS=("qstgnn_angle_a","stgnn_angle_sine","stgnn_angle","stgnn_rbf32")
MASKS=tuple(m for m in product((0,1),repeat=4) if sum(m)>=2)
ALL=(1,1,1,1)
DEFAULT={"conv_out":16,"gat_heads":2,"lstm_hidden":32,"dropout":.2,
         "batch_size":32,"learning_rate":.001,"weight_decay":.0001}
CHOICES={"conv_out":[8,16,32],"gat_heads":[1,2,4],"lstm_hidden":[16,32,64],
         "dropout":[.1,.2,.3,.4],"batch_size":[16,32,64]}
LOG_RANGES={"learning_rate":[.0003,.003],"weight_decay":[1e-5,1e-3]}
EXPECTED={"schema_version":1,"phase":"5D","models":list(MODELS),"seeds":list(SEEDS),
          "tuning_seed":42,"tpe_seed":42,"tpe_startup_trials":4,"trials":12,
          "folds":4,"fold_seed":42,"cgwo_iterations":50,"cgwo_wolves":5,
          "cgwo_seeds":list(SEEDS),"min_features":2,"proxy":"standardized_balanced_ridge_alpha_1",
          "mask_objective":"mean_fold_AP_then_mean_balanced_accuracy_then_fewer_features_then_lexicographic",
          "mask_policy":"exact_best_common_mask_with_CGWO_gap_recorded",
          "imputation":"fit_storm_angle_mean_excluded_channels",
          "fixed_graph":DEFAULT,"categorical":CHOICES,"log_ranges":LOG_RANGES,
          "epochs":50,"patience":8,"risk_threshold":.43,"noise":"none","shots":None,
          "feature_engine":"independent_exact_numpy","parity_atol":1e-5}


def validate_config(d):
    if d!=EXPECTED: raise ValueError("Unsupported fixed Phase 5D protocol.")
    return d


def mask_tuple(mask):
    m=tuple(mask)
    if m not in MASKS: raise ValueError("Expected four binary feature flags, at least two selected.")
    return m


def sliced(part,ids):
    return Partition(*(getattr(part,k)[ids] for k in ("X_raw","X_angle","y","storm_id","snapshot_id")))


def fold_evidence(train,folds):
    out=[]
    for i,(a,b) in enumerate(folds):
        if set(train.storm_id[a]) & set(train.storm_id[b]):raise ValueError("Storm overlap")
        out.append({"fold":i,"fit_storms":sorted(set(map(str,train.storm_id[a]))),
                    "assessment_storms":sorted(set(map(str,train.storm_id[b]))),
                    "fit_snapshot_ids":list(map(str,train.snapshot_id[a])),
                    "assessment_snapshot_ids":list(map(str,train.snapshot_id[b])),
                    "fit_labels":int(train.y[a].size),"assessment_labels":int(train.y[b].size),
                    "fit_positive":int(train.y[a].sum()),"assessment_positive":int(train.y[b].sum())})
    return out


def evaluate_mask(train,folds,mask):
    """Legacy class-balanced Ridge family, now on grouped inner TRAIN AP."""
    mask=mask_tuple(mask);records=[]
    for fold,(a,b) in enumerate(folds):
        x=proxy_rows(train.X_angle[a],mask);v=proxy_rows(train.X_angle[b],mask)
        y=train.y[a].ravel();z=train.y[b].ravel()
        est=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1.,class_weight="balanced"))
        est.fit(x,y);score=est.decision_function(v)
        ap=float(average_precision_score(z,score))
        ba=float(balanced_accuracy_score(z,est.predict(v)))
        records.append({"fold":fold,"AP":ap,"balanced_accuracy":ba})
    return {"mask":list(mask),"folds":records,
            "mean_AP":float(np.mean([r["AP"] for r in records])),
            "mean_balanced_accuracy":float(np.mean([r["balanced_accuracy"] for r in records]))}


def rank_key(r):
    return (-r["mean_AP"],-r["mean_balanced_accuracy"],sum(r["mask"]),tuple(r["mask"]))


def run_cgwo(evaluate,seed,iterations=50):
    """Retain the five-wolf binary update/chaotic schedule from validation_audit.
    Only the declared grouped objective and ranking change; exact reference
    is evaluated separately, never used to steer CGWO.
    """
    rng=np.random.default_rng(seed);cache={};trace=[];history=[];leaders=[]
    def repair(m):
        m=np.asarray(m,dtype=int).copy()
        missing=max(0,2-int(m.sum()))
        if missing:m[rng.choice(np.flatnonzero(m==0),missing,replace=False)]=1
        return m
    wolves=np.stack([repair(m) for m in rng.integers(0,2,(5,4))])
    start=perf_counter()
    for step,z in enumerate(chaos(iterations=iterations)):
        for wolf,m in enumerate(wolves):
            key=mask_tuple(map(int,m));new=key not in cache
            if new:cache[key]=evaluate(key)
            trace.append({"iteration":step+1,"wolf":wolf,"mask":list(key),"new_objective_evaluation":new,
                          "mean_AP":cache[key]["mean_AP"],"mean_balanced_accuracy":cache[key]["mean_balanced_accuracy"]})
        leaders=sorted(cache.values(),key=rank_key)[:3]
        top=[np.array(r["mask"]) for r in leaders]
        while len(top)<3:top.append(top[-1])
        a=2*(1-step/iterations)*z
        for i,w in enumerate(wolves):
            proposals=[leader-(2*a*rng.random(4)-a)*np.abs(2*rng.random(4)*leader-w) for leader in top]
            p=1/(1+np.exp(-10*(np.mean(proposals,axis=0)-.5)))
            wolves[i]=repair(rng.random(4)<p)
        history.append({"iteration":step+1,"chaos":z,"best_mask":leaders[0]["mask"],
                        "best_mean_AP":leaders[0]["mean_AP"],"unique_masks":len(cache)})
    return {"seed":seed,"best":leaders[0],"unique_mask_evaluations":len(cache),"proposals":len(trace),
            "elapsed_seconds":perf_counter()-start,"history":history,"trace":trace,"evaluations":list(cache.values())}


def screen_masks(train,folds,threads=2):
    with threadpool_limits(limits=threads):
        evaluate=lambda mask:evaluate_mask(train,folds,mask)
        cgwo=[run_cgwo(evaluate,seed) for seed in SEEDS]
        start=perf_counter();exact=sorted([evaluate(m) for m in MASKS],key=rank_key);elapsed=perf_counter()-start
    for r in cgwo:
        r["AP_gap_to_exact"]=exact[0]["mean_AP"]-r["best"]["mean_AP"]
        r["same_mask_as_exact"]=r["best"]["mask"]==exact[0]["mask"]
    return {"feature_names":list(FEATURE_NAMES),"selected_mask":exact[0]["mask"],"all_features_mask":list(ALL),
            "regimes":regimes(exact[0]["mask"]),"exact":exact,"exact_elapsed_seconds":elapsed,"cgwo":cgwo,
            "fold_evidence":fold_evidence(train,folds)}


def regimes(mask):
    m=mask_tuple(mask)
    return {"all":list(ALL)} if m==ALL else {"all":list(ALL),"selected":list(m)}


def impute(train,assessment,mask):
    """Exclude variables without changing the four-wire or channel contract."""
    m=np.array(mask_tuple(mask),dtype=bool)
    tr=np.array(train.X_angle,copy=True);va=np.array(assessment.X_angle,copy=True)
    means=rows_of(tr).mean(axis=0)
    tr[...,~m]=means[~m];va[...,~m]=means[~m]
    return tr,va,means


def feature_pair(model,train,assessment,mask,seed,threads=2,check_parity=False):
    if model not in MODELS or seed not in SEEDS:raise ValueError("Unknown registered representation/seed.")
    if set(train.storm_id)&set(assessment.storm_id):raise ValueError("Feature fit/assessment storms overlap.")
    start=perf_counter()
    with threadpool_limits(limits=threads):
        tr,va,means=impute(train,assessment,mask)
        meta={"mask":list(mask),"fit_mean":means.tolist(),"fit_snapshots":len(tr),
              "assessment_snapshots":len(va),"model":model,"seed":seed,"parity":None}
        if model=="stgnn_angle":x,v=tr,va
        elif model in ("qstgnn_angle_a","stgnn_angle_sine"):
            def extend(t):
                fun,c=(a_exact,A) if model=="qstgnn_angle_a" else (classical_a,SINE)
                y=fun(rows_of(t),c,seed).reshape(t.shape)
                return np.concatenate([t,y],axis=-1).astype(np.float32)
            x,v=extend(tr),extend(va)
            if model=="qstgnn_angle_a" and check_parity:
                from src.phase5b_parity import parity_candidate
                rows=rows_of(tr);ids=np.random.default_rng(seed+54000).choice(len(rows),size=min(12,len(rows)),replace=False)
                p=parity_candidate(A,rows[ids],seed,1e-5,"pennylane",None)
                if not p["passed"]:raise ValueError("Masked A independent parity failed.")
                meta["parity"]={**p,"sample_fit_row_indices":ids.tolist()}
        else:
            rows=rows_of(tr);banks,scaler=select_banks(rows,np.arange(len(rows)),seed,32)
            ids=banks["coverage"];l=rows[ids]
            def mapped(t):return rbf_match(rows_of(t),l,scaler,RBF32["gamma"]).reshape(*t.shape[:-1],32).astype(np.float32)
            x,v=mapped(tr),mapped(va)
            meta.update(landmark_fit_row_indices=ids.tolist(),landmarks=l.tolist(),
                        rbf_mean=scaler.mean_.tolist(),rbf_scale=scaler.scale_.tolist())
    if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError("Nonfinite map.")
    meta["feature_seconds"]=perf_counter()-start
    return np.ascontiguousarray(x,dtype=np.float32),np.ascontiguousarray(v,dtype=np.float32),meta


def check_feature_meta(meta,model,train,assessment,mask,seed,require_parity=True):
    """Reconstruct fitting-only provenance from original inputs, not report IDs."""
    if (meta["model"]!=model or meta["mask"]!=list(mask) or meta["seed"]!=seed or
        meta["fit_snapshots"]!=len(train.y) or meta["assessment_snapshots"]!=len(assessment.y) or
        not np.isfinite(meta["feature_seconds"]) or meta["feature_seconds"]<0):
        raise ValueError("Feature provenance mismatch.")
    tr,_,mean=impute(train,assessment,mask)
    if not np.allclose(meta["fit_mean"],mean,rtol=0,atol=1e-10):
        raise ValueError("Imputation means do not match fit storms.")
    if model=="stgnn_rbf32":
        rows=rows_of(tr);banks,scaler=select_banks(rows,np.arange(len(rows)),seed,32)
        ids=banks["coverage"]
        if (meta["landmark_fit_row_indices"]!=ids.tolist() or
            not np.allclose(meta["landmarks"],rows[ids],rtol=0,atol=1e-10) or
            not np.allclose(meta["rbf_mean"],scaler.mean_,rtol=0,atol=1e-10) or
            not np.allclose(meta["rbf_scale"],scaler.scale_,rtol=0,atol=1e-10)):
            raise ValueError("RBF fit-storm bank/scaler mismatch.")
    if model=="qstgnn_angle_a" and require_parity:
        n=int(np.prod(tr.shape[:-1]))
        ids=np.random.default_rng(seed+54000).choice(n,size=min(12,n),replace=False)
        p=meta["parity"]
        if (not p or not p["passed"] or p["candidate_id"]!=A["id"] or p["seed"]!=seed or
            p["sample_fit_row_indices"]!=ids.tolist() or p["backend"]!="pennylane" or
            p["tolerance"]!=1e-5 or not all(np.isfinite(p[k]) and 0<=p[k]<=1e-5 for k in
                ("analytic_vs_pennylane_max_abs_error","backend_vs_analytic_max_abs_error","backend_vs_pennylane_max_abs_error"))):
            raise ValueError("A masked-input parity provenance mismatch.")


def validate_params(params):
    if set(params)!=set(DEFAULT):raise ValueError("Incomplete graph parameters.")
    for k,v in CHOICES.items():
        if params[k] not in v:raise ValueError("Invalid parameter "+k)
    for k,(lo,hi) in LOG_RANGES.items():
        if not np.isfinite(params[k]) or not lo<=params[k]<=hi:raise ValueError("Invalid parameter "+k)
    return params


def graph_config(base,params):
    validate_params(params)
    cfg=copy.deepcopy(base)
    if any(cfg["stgnn"][k]!=v for k,v in DEFAULT.items()) or cfg["stgnn"]["epochs"]!=50 or cfg["stgnn"]["patience"]!=8:
        raise ValueError("Fixed Phase 3 graph settings changed.")
    cfg["stgnn"].update(params)
    return cfg


def suggest(trial):
    return {**{k:trial.suggest_categorical(k,v) for k,v in CHOICES.items()},
            **{k:trial.suggest_float(k,*v,log=True) for k,v in LOG_RANGES.items()}}


def tune_trials(evaluate,n_trials=12):
    """The same standalone TPE study/seed/budget for every model and mask."""
    import optuna
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=4),
                              pruner=optuna.pruners.NopPruner())
    study.enqueue_trial(DEFAULT)
    ledger=[]
    for _ in range(n_trials):
        trial=study.ask();params=validate_params(suggest(trial));start=perf_counter()
        rows=[]
        try:
            rows=evaluate(params)
            if len(rows)!=4 or [r["fold"] for r in rows]!=list(range(4)) or not all(r["AP"] is not None and np.isfinite(r["AP"]) and 0<=r["AP"]<=1 for r in rows):
                raise ValueError("Incomplete fold assessment.")
            ap=float(np.mean([r["AP"] for r in rows]))
            study.tell(trial,ap)
            status="ok";error=None
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            study.tell(trial,state=optuna.trial.TrialState.FAIL)
            ap=None;status="failed";error=f"{type(exc).__name__}: {exc}"
        ledger.append({"trial":trial.number,"params":params,"folds":rows,"mean_AP":ap,"status":status,
                       "error":error,"elapsed_seconds":perf_counter()-start})
    return ledger


def winner(ledger):
    success=[r for r in ledger if r["status"]=="ok"]
    if not success:raise ValueError("No successful trial.")
    return min(success,key=lambda r:(-r["mean_AP"],r["trial"]))


def variants(choices):
    return {f"{m}__{regime}__{kind}":{"model":m,"regime":regime,"kind":kind,
                "mask":mask,"params":DEFAULT if kind=="fixed" else choices["winners"][m][regime]["params"]}
            for m in MODELS for regime,mask in choices["regimes"].items() for kind in ("fixed","bo")}
