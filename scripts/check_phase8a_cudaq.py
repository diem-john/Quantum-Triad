"""Optional CUDA-Q 0.16 channel/target smoke probe (not the sweep engine).

Run each target separately; failures are explicit. Compare small circuit
samples to analytic probabilities with a predeclared tolerance.
"""
import argparse
import json
from pathlib import Path
import time

def register_channel(noise, op, wires, channel, num_controls=0):
    """CUDA-Q names controlled gates by their base operation plus controls."""
    if num_controls:
        # For CNOT, register X with exactly one control. No noise is attached
        # to the unconditional X used to prepare the control in |1>.
        noise.add_all_qubit_channel(op, channel, num_controls)
    else:
        noise.add_channel(op, wires, channel)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=("density-matrix-cpu","nvidia"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("Refusing to overwrite capability report.")
    import cudaq
    report={"target":a.target,"cudaq_version":str(cudaq.__version__),"model":"toy channel tests; no data or model predictions",
            "shots":20000,"error_probability":.05,"absolute_tolerance":.015,"results":[]}
    try:
        report["available_targets"]=[str(t) for t in cudaq.get_targets()]
        cudaq.set_target(a.target)
        cudaq.set_random_seed(8501)
        @cudaq.kernel
        def excited():
            q=cudaq.qubit()
            x(q)
        @cudaq.kernel
        def pair():
            q=cudaq.qvector(2)
            x(q[0])
            x.ctrl(q[0],q[1])
        # Phase flip follows the RY preparation, before the H measurement rotation.
        @cudaq.kernel
        def phase_one():
            q=cudaq.qubit()
            ry(1.5707963267948966,q)
            h(q)
        for name,op,wires,controls,cls,kernel,correct,expected in (
            ("depol1","x",[0],0,"DepolarizationChannel",excited,"1",1-2*.05/3),
            ("amplitude","x",[0],0,"AmplitudeDampingChannel",excited,"1",.95),
            ("phase","ry",[0],0,"PhaseFlipChannel",phase_one,"0",.95),
            ("bitflip","x",[0],0,"BitFlipChannel",excited,"1",.95),
            ("depol2","x",[0,1],1,"Depolarization2",pair,"11",1-12*.05/15)):
            record={"channel":name,"expected_probability":expected,"operation":op,"num_controls":controls}
            try:
                start=time.perf_counter()
                noise=cudaq.NoiseModel()
                register_channel(noise,op,wires,getattr(cudaq,cls)(.05),controls)
                counts=cudaq.sample(kernel,shots_count=report["shots"],noise_model=noise)
                observed=counts.get(correct,0)/report["shots"] if hasattr(counts,"get") else counts[correct]/report["shots"]
                record.update(observed_probability=observed,seconds=time.perf_counter()-start,
                              passed=abs(observed-expected)<=report["absolute_tolerance"])
            except Exception as exc:record.update(passed=False,error=f"{type(exc).__name__}: {exc}")
            report["results"].append(record)
    except Exception as exc:report["target_error"]=f"{type(exc).__name__}: {exc}"
    report["all_passed"]=len(report["results"])==5 and all(r["passed"] for r in report["results"])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    return 0 if report["all_passed"] else 1
if __name__=="__main__":raise SystemExit(main())
