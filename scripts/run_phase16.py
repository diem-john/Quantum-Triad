"""Phase 16: independent shot-measured head on frozen Phase15 graph features + CTQW."""
import argparse, json, os, time, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.linalg import expm
from types import SimpleNamespace
from src.phase16_analysis import (midpoint_indices,fit_projection,project,readout_unitary,born_probability,
    sets_and_metrics,active_edges,components,walk_components,component_audit)
from scripts.prepare_phase2 import verify,staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit, inventory,verify_inventory,read_json,versions
from src.phase2_data import sha256_file
from src.phase14_kernel import descriptor,validate_graph,fidelity
from src.phase12_kernel import a_feature,classic,transform
from src.phase11d_kernel import LANDMARKS

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase16.json"

def require_cfg():
    c=read_json(GATE)
    if (c["fold"],c["fraction"],c["model"],c["seeds"],c["target"])!=(0,100,"qp_adaptive",[42,43,44],"nvidia"):
        raise ValueError("Phase16 fixed scope changed")
    if c["conditions"]!={"shot256":[256,0.0],"shot1024":[1024,0.0],"readout_bitflip1024":[1024,0.02]}:
        raise ValueError("Phase16 condition scope changed")
    return c

def provenance(dataset,root,c,seed):
    m=verify(dataset)
    if m["dataset_id"]!=c["dataset_id"] or m["risk_threshold"]!=.43 or not m["candidate_checks_passed"]:
        raise ValueError("Wrong approved candidate")
    p=root/"summary"/"run_manifest.json"
    if sha256_file(p)!=c["phase15_manifest_sha256"]:raise ValueError("Phase15 summary not accepted")
    summary=read_json(p);verify_inventory(p.parent,p.name,summary)
    if summary["git"]["commit"]!=c["phase15_sha"] or not summary["complete"]:
        raise ValueError("Phase15 source mismatch")
    f=root/"runs"/"fold0";fm=f/"run_manifest.json"
    if sha256_file(fm)!=summary["fold_provenance"][0]["manifest_sha256"]:raise ValueError("Phase15 fold provenance")
    manifest=read_json(fm);verify_inventory(f,fm.name,manifest)
    if manifest["fold"]!=0 or manifest["identity"]!=summary["identity"]:raise ValueError("Phase15 fold identity")
    path=f/"p100"/"checkpoints"/f"qp_adaptive_s{seed}.pt"
    return m,path,sha256_file(path),sha256_file(p)

def read_parts(dataset,fit_ids):
    keys=("X_angle","y","storm_id","snapshot_id","origin_utc_s")
    parts={}
    with np.load(dataset/"historical.npz",allow_pickle=False) as z:
        e=z["edge_index"].copy();bus=z["bus_id"].copy();validate_graph(e,bus)
        fit=np.isin(z["snapshot_id"].astype(str),list(fit_ids))
        if not np.all(z["partition"][fit]=="train") or sum(fit)!=len(fit_ids):raise ValueError("Invalid Phase15 fit IDs")
        for name,mask in (("fit",fit),("calibration",z["partition"]=="calibration"),
                          ("historical_test",z["partition"]=="test")):
            ix=midpoint_indices(z["storm_id"],z["origin_utc_s"],mask)
            parts[name]={k:z[k][ix].copy() for k in keys}
    with np.load(dataset/"danas.npz",allow_pickle=False) as z:
        if not np.array_equal(e,z["edge_index"]) or not np.array_equal(bus,z["bus_id"]):raise ValueError("Danas graph mismatch")
        ix=midpoint_indices(z["storm_id"],z["origin_utc_s"])
        parts["danas"]={k:z[k][ix].copy() for k in keys}
    for i,a in enumerate(parts.values()):
        for b in list(parts.values())[i+1:]:
            if set(a["storm_id"])&set(b["storm_id"]):raise ValueError("Storm leakage")
    if len(parts["calibration"]["y"])!=14 or len(parts["historical_test"]["y"])!=20 or len(parts["danas"]["y"])!=1:
        raise ValueError("Unexpected fixed assessment roster")
    return parts,e,bus

def check_circuit_parity(q):
    rng=np.random.default_rng(16001)
    a=rng.uniform(-np.pi,np.pi,(3,4,4));t=descriptor(rng.uniform(-np.pi,np.pi,(2,33,4,4))).reshape(-1,4,4)[:6]
    p=np.array([.8,.9,1.1,1.2,.5,.7,.9,1.1])
    qa=q.a_features(a.reshape(-1,4),"A parity").reshape(3,16)
    aerr=float(np.max(abs(qa-a_feature(a,"quantum"))))
    st=q.topo_states(t,p,"B parity")
    berr=float(np.max(abs(abs(st@st.conj().T)**2-fidelity(t,t,p))))
    e=q.walk_exact([(1,2)],1,8,.7)
    expected=np.zeros(64);expected[1]=np.cos(.7)**2;expected[2]=np.sin(.7)**2
    werr=max(abs(e-expected))
    if max(aerr,berr,werr)>2e-4:raise ValueError(f"Quantum backend parity: {aerr} {berr} {werr}")
    return dict(a_max_error=aerr,b_max_error=berr,walk_max_error=float(werr))

def graph_features(q,part,bank):
    angles=part["X_angle"];shape=angles.shape[:2];rows=angles.reshape(-1,4,4)
    a=q.a_features(rows.reshape(-1,4)).reshape(*shape,16)
    top=descriptor(angles).reshape(-1,4,4)
    b=bank["models"];l=np.asarray(bank["landmark_histories"])
    st=q.topo_states(top,b["quantum"]["params"]);ls=q.topo_states(l,b["quantum"]["params"],"Landmark CUDA-Q")
    k=np.clip(abs(st@ls.conj().T)**2,0,1)
    bq=transform(k,np.array(b["quantum"]["whitening"])).reshape(*shape,LANDMARKS)
    sc=SimpleNamespace(transform=lambda row:(row-np.asarray(bank["rbf_mean"]))/np.asarray(bank["rbf_scale"]))
    poly=classic(top,l,np.asarray(b["poly"]["params"]),sc,"poly")
    bp=transform(poly,np.asarray(b["poly"]["whitening"])).reshape(*shape,LANDMARKS)
    return np.concatenate([a,bq,bp],axis=-1).astype(np.float32)

def extract(q,torch,model,art,part,bank):
    # Capture actual pre-classifier fused representation h_f without changing
    # the existing forward implementation. All A/B quantum states from CUDA-Q.
    k=graph_features(q,part,bank)
    x=(part["X_angle"]-np.asarray(art["mean"]))/np.asarray(art["scale"])
    x=np.ascontiguousarray(x.transpose(0,1,3,2),np.float32)
    captured=[]
    hook=model.fc.register_forward_pre_hook(lambda _,args: captured.append(args[0].detach().cpu().numpy()))
    try:
        with torch.inference_mode():
            pred=model(torch.from_numpy(x),torch.from_numpy(k)).detach().cpu().numpy()
    finally:hook.remove()
    emb=np.concatenate(captured)
    if len(emb)!=part["y"].size or pred.shape!=part["y"].shape:raise ValueError("Frozen graph embedding alignment")
    return emb,pred

def evaluate_walk(q,edges,config):
    t=config["walk_time"];steps=config["walk_trotter_steps"];shots=config["walk_shots"]
    # exact classical baseline is graph connectivity, exact matrix evolution
    # is an independent circuit-error reference, never used to form quantum islands.
    h=np.zeros((64,64))
    for u,v in edges:h[u,v]=h[v,u]=1
    ref=abs(expm(-1j*h*t).T[1:34,1:34])**2
    exact=[];counts=[]
    for start in range(1,34):
        exact.append(q.walk_exact(edges,start,steps,t))
        counts.append(q.walk_sample(edges,start,steps,t,shots))
    exact=np.array(exact);counts=np.array(counts);p=exact[:,1:34];s=counts[:,1:34]/shots
    thresh=config["walk_transition_threshold"];r=components(edges)
    e=walk_components(p,thresh);v=walk_components(s,thresh)
    return dict(exact=e,shot=v,reference=r,exact_audit=component_audit(e,r),shot_audit=component_audit(v,r),
                transition_max_abs_error=float(abs(ref-p).max()),invalid_state_mass=float(1-p.sum(1).min()),
                invalid_shots=int(counts.sum()-counts[:,1:34].sum())),exact,counts

def run(a):
    c=require_cfg()
    if a.seed not in c["seeds"]:raise ValueError("Seed not authorized")
    git=clean_commit()
    m,path,ch,prior_sha=provenance(a.dataset,a.phase15,c,a.seed)
    # PyTorch CPU in the separate CUDA-Q environment; actual CUDA-Q simulation
    # on NVIDIA GPU; prevents CUDA 12.4 torch / CUDA-Q 12.x library conflicts.
    import torch
    torch.set_num_threads(a.threads)
    from src.phase15_graph import Network
    import src.phase16_cudaq as q
    q.configure(a.seed)
    print(f"CUDA-Q {q.cudaq.__version__} | target={q.cudaq.get_target().name}",flush=True)
    with staged_directory(a.output_dir) as out:
        parity=check_circuit_parity(q)
        art=torch.load(path,map_location="cpu",weights_only=True)
        if (art["model"],art["outer_fold"],art["fraction"],art["seed"])!=("qp_adaptive",0,100,a.seed):
            raise ValueError("Checkpoint scope")
        parts,e,bus=read_parts(a.dataset,art["fit_snapshot_ids"])
        if not np.array_equal(np.asarray(art["edges"]),e):raise ValueError("Frozen checkpoint topology")
        bank=art["bank"]["sources"]["topo"]
        if not set(bank["landmark_snapshot_ids"]).issubset(set(art["fit_snapshot_ids"])):raise ValueError("Landmark leakage")
        model=Network(e,33,art["config"]).eval();model.load_state_dict(art["state_dict"],strict=True)
        # Independently replay a predeclared Phase15 OOF row before new fitting.
        from src.phase15_analysis import roster
        old=a.phase15/"runs"/"fold0"/"p100"/"oof_scores.npz"
        idx=next(i for i,v in enumerate(roster(100)) if v["seed"]==a.seed and v["model"]=="qp_adaptive" and v["id"]=="ideal")
        with np.load(old,allow_pickle=False) as z:
            ref_id=str(z["snapshot_id"][0]);ref_score=z["scores"][idx,0].copy()
        with np.load(a.dataset/"historical.npz",allow_pickle=False) as z:
            ix=np.flatnonzero(z["snapshot_id"].astype(str)==ref_id)
            if len(ix)!=1:raise ValueError("Missing Phase15 replay snapshot")
            replay={k:z[k][ix].copy() for k in ("X_angle","y","storm_id","snapshot_id")}
        _,replay_score=extract(q,torch,model,art,replay,bank)
        replay_error=float(np.max(abs(replay_score[0]-ref_score)))
        if replay_error>2e-3:raise RuntimeError(f"Phase15 frozen score replay mismatch {replay_error}")
        parity["frozen_graph_replay_max_abs"]=replay_error
        # Freeze learned graph and kernel maps; fit new readout using only one
        # deterministic fit snapshot/storm, before any calibration/test scoring.
        fit_h,fit_p=extract(q,torch,model,art,parts["fit"],bank)
        proj=fit_projection(fit_h);angles=project(fit_h,proj)
        train_states=q.head_states(angles);u,eig=readout_unitary(train_states,parts["fit"]["y"].ravel())
        kern,orientation,error=q.register_head(u,angles[:6])
        parity.update(readout_orientation=orientation,readout_errors=error)
        # Explicit noise-channel pilot before consuming evaluation data. Fail
        # closed if GPU applies neither the shot nor the bitflip contract.
        probe=angles[0];expected=float(born_probability(train_states[:1],u)[0])
        for noise in (0.0,.02):
            n=8192;observed=q.sample_unit(kern,probe,noise,n)/n
            want=expected*(1-2*noise)+noise
            if abs(observed-want)>.035:raise RuntimeError(f"CUDA-Q head channel pilot {noise}: {observed} vs {want}")
            parity[f"pilot_{noise}"]={"expected":want,"observed":observed}
        np.savez_compressed(out/"fit_readout.npz",**proj,unitary=u,eigenvalues=eig,
            fit_snapshot_id=parts["fit"]["snapshot_id"].astype(str),fit_storm_id=parts["fit"]["storm_id"].astype(str))
        write_json(out/"parity.json",parity)
        conditions=c["conditions"];results={};qrows=[];all_sets={}
        for pname in ("calibration","historical_test","danas"):
            part=parts[pname];emb,pred=extract(q,torch,model,art,part,bank)
            z=project(emb,proj);shape=part["y"].shape
            # ideal quantum-native head reference uses actual CUDA-Q state
            # vectors and fitted Born projector, verified above.
            exact=born_probability(q.head_states(z,"Ideal QCP reference"),u).reshape(shape).clip(0,1)
            counts={name:q.measure_head(kern,z,noise,shots,f"{pname} {name}").reshape(shape)
                    for name,(shots,noise) in conditions.items()}
            probs={"frozen_graph_cp":pred,"quantum_head_exact_cp":exact,
                   **{name:counts[name]/shots for name,(shots,_) in conditions.items()}}
            results[pname]=(probs,counts)
            np.savez_compressed(out/f"{pname}_scores.npz",labels=part["y"],snapshot_id=part["snapshot_id"].astype(str),
                storm_id=part["storm_id"].astype(str),bus_id=bus,**probs,**{"count_"+k:v for k,v in counts.items()})
        cal=parts["calibration"]["y"];calp=results["calibration"][0]
        for name in ("historical_test","danas"):
            for cond,tp in results[name][0].items():
                for method in ("pooled_bus","storm_max"):
                    sets,metrics=sets_and_metrics(calp[cond],cal,tp,parts[name]["y"],c["calibration_alpha"],method)
                    qrows.append(dict(seed=a.seed,partition=name,condition=cond,**metrics))
                    all_sets[(name,cond,method)]=sets
            np.savez_compressed(out/f"{name}_sets.npz",**{cond+"_"+method:s for (part,cond,method),s in all_sets.items() if part==name})
        pd.DataFrame(qrows).to_csv(out/"qcp_metrics.csv",index=False)
        # Matched structural and deterministic risk-driven scenarios.
        tests=[("intact",[]),("bus6",[6]),("bus6_18_25",[6,18,25]),("all_buses",list(bus))]
        driver="shot1024"
        for name,limit in (("historical_test",c["historical_case_limit"]),("danas",1)):
            ids=parts[name]["storm_id"].astype(str)
            order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(ids[i].encode()).hexdigest())[:limit]
            for i in order:
                tag=f"{name}:{parts[name]['snapshot_id'][i]}"
                # Predicted masks, not realized failures. No labels consulted.
                plain=results[name][0][driver][i]>=.5
                # Use same native readout scores versus its calibrated sets.
                codes=all_sets[name,driver,"pooled_bus"][i]
                tests.extend([(tag+":point",bus[plain].tolist()),
                              (tag+":singleton1",bus[codes==2].tolist()),
                              (tag+":conservative",bus[(codes&2>0)|(codes==0)].tolist())])
        rows=[];cache={};exact_frames=[];shot_frames=[]
        for label,failed in tqdm(tests,desc="CTQW cases",unit="case"):
            edges=active_edges(e,failed);key=tuple(edges)
            if key not in cache:
                start=time.perf_counter();res,exact,counts=evaluate_walk(q,edges,c)
                res["cudaq_and_reference_seconds"]=time.perf_counter()-start;cache[key]=(res,exact,counts)
            else:res,exact,counts=cache[key]
            exact_frames.append(exact);shot_frames.append(counts)
            rows.append(dict(seed=a.seed,scenario=label,failed_buses=json.dumps(list(map(int,failed))),
                active_edges=len(edges),candidate_exact=json.dumps(res["exact"]),candidate_shot=json.dumps(res["shot"]),
                reference=json.dumps(res["reference"]),**{"exact_"+k:v for k,v in res["exact_audit"].items()},
                **{"shot_"+k:v for k,v in res["shot_audit"].items()},
                transition_max_abs_error=res["transition_max_abs_error"],invalid_state_mass=res["invalid_state_mass"],
                invalid_shots=res["invalid_shots"],cached_graph_reused=sum(tuple(active_edges(e,z))==key for _,z in tests[:len(rows)])>0,
                cudaq_and_reference_seconds=res["cudaq_and_reference_seconds"],electrical_feasibility="not_assessed"))
        pd.DataFrame(rows).to_csv(out/"ctqw_metrics.csv",index=False)
        np.savez_compressed(out/"ctqw_raw.npz",scenario=np.array([s for s,_ in tests]),exact=np.stack(exact_frames),counts=np.stack(shot_frames))
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",dict(phase="16",complete=True,git=git,seed=a.seed,dataset_id=m["dataset_id"],
            phase15_manifest_sha256=prior_sha,checkpoint_sha256=ch,config_sha256=sha256_file(GATE),target="nvidia",
            packages=versions(),device=os.getenv("CUDA_VISIBLE_DEVICES"),fit_storms=len(parts["fit"]["y"]),
            calibration_storms=14,historical_assessment_storms=20,danas_cases=1,quantum_readout="new fit-only rank8 measurement head",
            independent_confirmation=False,electrical_feasibility=False,unique_ctqw_graphs=len(cache),
            qcp_rows=len(qrows),ctqw_rows=len(rows),file_sha256=inventory(out,"run_manifest.json")))
    print(f"Phase 16 seed {a.seed} complete: {a.output_dir}",flush=True)

def summary(a):
    c=require_cfg();rows=[];islands=[];provenance=[]
    for seed in c["seeds"]:
        p=a.runs_root/f"s{seed}";m=read_json(p/"run_manifest.json");verify_inventory(p,"run_manifest.json",m)
        if not m["complete"] or (m["seed"],m["target"],m["dataset_id"],m["config_sha256"],m["phase15_manifest_sha256"])!=(seed,"nvidia",c["dataset_id"],sha256_file(GATE),c["phase15_manifest_sha256"]):
            raise ValueError("Missing/incompatible Phase16 seed")
        rows.append(pd.read_csv(p/"qcp_metrics.csv"));islands.append(pd.read_csv(p/"ctqw_metrics.csv"));provenance.append(m)
    if len({m["git"]["commit"] for m in provenance})!=1:raise ValueError("Mixed source commits")
    q=pd.concat(rows,ignore_index=True);w=pd.concat(islands,ignore_index=True)
    with staged_directory(a.output_dir) as out:
        q.to_csv(out/"qcp_per_seed.csv",index=False);w.to_csv(out/"ctqw_per_seed.csv",index=False)
        q.groupby(["partition","condition","method"])[["AP","AUROC","F1","F2","coverage","positive_coverage","simultaneous_snapshot_coverage","mean_size","singleton","ambiguous","empty"]].agg(["mean","std"]).to_csv(out/"qcp_summary.csv")
        w.groupby("scenario")[["exact_exact_match","shot_exact_match","exact_pair_agreement","shot_pair_agreement","transition_max_abs_error"]].agg(["mean","std"]).to_csv(out/"ctqw_summary.csv")
        write_json(out/"summary.json",dict(complete=True,seeds=c["seeds"],qcp_rows=len(q),ctqw_rows=len(w),
            exact_component_match_rate=float(w["exact_exact_match"].mean()),shot_component_match_rate=float(w["shot_exact_match"].mean()),
            independent_confirmation=False,electrical_feasibility=False,scope="bounded one-snapshot-per-storm, previously exposed historical assessment",
            quantum_target="nvidia",seed_manifest_sha256=[sha256_file(a.runs_root/f"s{s}"/"run_manifest.json") for s in c["seeds"]]))
    print((a.output_dir/"summary.json").read_text())

def preflight(a):
    import src.phase16_cudaq as q
    q.configure(420)
    result=check_circuit_parity(q)
    rng=np.random.default_rng(16000)
    angles=rng.uniform(-np.pi,np.pi,(24,4))
    states=q.head_states(angles,"Readout smoke fit")
    u,_=readout_unitary(states,np.r_[np.zeros(12,dtype=int),np.ones(12,dtype=int)])
    k,name,errs=q.register_head(u,angles[:6]);p=float(born_probability(states[:1],u)[0])
    result.update(orientation=name,readout_parity=errs)
    for noise in (0.0,.15,.02):
        count=q.sample_unit(k,angles[0],noise,20000)
        expected=p*(1-2*noise)+noise
        observed=count/20000
        print(f"GPU readout p_flip={noise:.3f}: observed={observed:.6f}, expected={expected:.6f}, "
              f"abs_error={abs(observed-expected):.6f}",flush=True)
        if abs(observed-expected)>.018:
            raise RuntimeError(f"GPU native readout/noise check failed: p_flip={noise}, "
                               f"observed={observed:.6f}, expected={expected:.6f}, tolerance=0.018")
        result["noise_"+str(noise)]={"observed":observed,"expected":expected}
    s=q.walk_sample([(1,2)],1,8,.7,8192)
    if abs(s[2]/8192-np.sin(.7)**2)>.025 or s.sum()-s[1]-s[2]!=0:
        raise RuntimeError("CUDA-Q CTQW finite-shot parity failure")
    result["walk_sample_p2"]=float(s[2]/8192)
    print(json.dumps(result,indent=2));print("PASS Phase16 NVIDIA GPU preflight")

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run");r.add_argument("--dataset",type=Path,required=True);r.add_argument("--phase15",type=Path,required=True)
    r.add_argument("--seed",type=int,required=True);r.add_argument("--threads",type=int,default=2);r.add_argument("--output-dir",type=Path,required=True)
    sub.add_parser("preflight")
    v=sub.add_parser("summary");v.add_argument("--runs-root",type=Path,required=True);v.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args(); {"run":run,"summary":summary,"preflight":preflight}[a.cmd](a)
