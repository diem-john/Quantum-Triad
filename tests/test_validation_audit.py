import numpy as np
import pytest
from src.validation_audit import sample_snapshots, proxy_rows, chaos, optimize_cgwo, binary_metrics
from src.qcp import conformal_quantile, binary_nonconformity, QuantumConformalPredictor


def test_mask():
    np.testing.assert_array_equal(proxy_rows(np.arange(24).reshape(1,2,3,4), [0,1,0,0]),
                                  [[1,5,9],[13,17,21]])


def test_chaos():
    a = list(chaos())
    assert a == list(chaos()) and len(set(a)) == 50
    with pytest.raises(ValueError):
        list(chaos(0.5))


def test_sampling():
    ids = np.repeat(["A","B","C","D"], [5,10,3,2])
    a = sample_snapshots(ids,8)
    np.testing.assert_array_equal(a,sample_snapshots(ids,8))
    assert len(set(a)) == 8 and set(ids[a]) == set(ids)
    with pytest.raises(ValueError):
        sample_snapshots(ids,3)


def test_cgwo():
    x = np.random.default_rng(5).normal(size=(20,3,4,4))
    y = (x[:,:,:,1].mean(axis=2)>0).astype(int)
    a = optimize_cgwo(x[:12],y[:12],x[12:],y[12:],iterations=8)
    b = optimize_cgwo(x[:12],y[:12],x[12:],y[12:],iterations=8)
    np.testing.assert_array_equal(a["mask"],b["mask"])
    assert a["score"] == b["score"] <= a["exact_score"]
    assert a["mask"].sum() >= 2


def test_quantile():
    assert conformal_quantile([.1,.2,.4,.8],.4) == .4
    assert conformal_quantile([.1,.2,.4,.8],.1) == 1
    with pytest.raises(ValueError):
        conformal_quantile([],.1)


def test_qcp():
    p = np.array([.1,.3,.7,.9])
    y = np.array([0,1,1,0])
    q = QuantumConformalPredictor(alpha=.4)
    assert q.calibrate(y_cal=y,cal_probs=np.column_stack((1-p,p))) == conformal_quantile(binary_nonconformity(p,y),.4)
    assert q.predict_sets(test_probs=[[.5,.5]]) == [[0,1]]


def test_metrics():
    m = binary_metrics([1,1,1,0,0],[1,0,1,1,0])
    assert (m["TP"],m["TN"],m["FP"],m["FN"]) == (2,1,1,1)
    assert m["F1"] == pytest.approx(2*m["Pre"]*m["Rec"]/(m["Pre"]+m["Rec"]))


def test_ctqw_partition_audit():
    from src.validation_audit import compare_island_partitions
    reference = [{1,2}, {3}]
    assert compare_island_partitions([1,2,3], [{3},{2,1}], reference)["exact_match"]
    assert not compare_island_partitions([1,2,3], [{1},{2},{3}], reference)["exact_match"]
    invalid = compare_island_partitions([1,2,3], [{1,2},{2,3}], reference)
    assert not invalid["valid_partition"] and invalid["duplicate_assignments"] == 1
