from src.progress import ProgressReporter,read_state,phase11b_state,LiveProgress,ProgressState
import pytest

def test_atomic_reporter(tmp_path):
    p=tmp_path/"f0.json"
    assert read_state(p,5).done==0
    r=ProgressReporter(p,5);r.set_stage("noise");r.update(2)
    assert read_state(p,5)==ProgressState(2,5,"noise")
    r.update(3,"done");assert read_state(p,5).done==5
    with pytest.raises(ValueError):r.update(1)
    assert read_state(p,5).done==5

def test_phase11b_log_counts_completed_units(tmp_path):
    p=tmp_path/"f0.log";assert phase11b_state(p,0).done==0
    p.write_text("outer 0 plain_attention trial 1/12 mean inner AP=0.7\n"
                 "outer 0 plain_attention trial 1/12 mean inner AP=0.7\n"
                 "outer 0 quantum_kernel_attention seed 42: frozen refit complete\n"
                 "outer 1 rbf_attention trial 1/12 mean inner AP=0.7\n")
    s=phase11b_state(p,0);assert s.done==4 and s.total==156
    with p.open("a") as w:w.write("Phase 11B failed: ValueError: test\n")
    assert phase11b_state(p,0).stage=="failed"
    with LiveProgress({"f0":156},enabled=False) as bar:
        bar.refresh({"f0":s});assert bar.done==4
        with pytest.raises(ValueError):bar.refresh({"f0":ProgressState(3,156)})

def test_all_phase11b_records_count_without_double_count(tmp_path):
    from src.progress import FAMILIES
    p=tmp_path/"worker.log"
    p.write_text("\n".join([f"outer 2 {m} trial {j}/12 mean inner AP=.7" for m in FAMILIES for j in range(1,13)]
                            +[f"outer 2 {m} seed {s}: frozen refit complete" for m in FAMILIES for s in (42,43,44)]))
    assert phase11b_state(p,2)==ProgressState(156,156,"fits done")

def test_tqdm_display_smoke():
    pytest.importorskip("tqdm")
    with LiveProgress({"gpu0":2,"gpu1":2},"Smoke",unit="epoch") as bar:
        bar.refresh({"gpu0":ProgressState(1,2,"training"),"gpu1":ProgressState(0,2,"waiting")})
        assert bar.bar.n==1 and bar.bar.total==4
        bar.refresh({"gpu0":ProgressState(2,2,"done"),"gpu1":ProgressState(2,2,"done")})
        assert bar.bar.n==4

def test_per_worker_tqdm_display_smoke():
    pytest.importorskip("tqdm")
    with LiveProgress({"f0":2,"f1":2},"Epoch smoke",unit="epoch",per_worker=True) as live:
        live.refresh({"f0":ProgressState(1,2,"training"),"f1":ProgressState(0,2,"queued")})
        assert live.bar.n==1 and live.worker_bars["f0"].n==1
        live.refresh({"f0":ProgressState(2,2,"done"),"f1":ProgressState(2,2,"done")})
        assert live.bar.n==4 and live.worker_bars["f1"].n==2
