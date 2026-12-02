"""Remove the entire central branch while preserving the already-selected tree mix."""
from pathlib import Path
import sys

import audit as A
import central_width as C
import study as S
import numpy as np

HERE = Path(__file__).resolve().parent


def predict():
    audited = S.read(HERE/"joint_audit.json")
    assert audited["status"]=="passed" and audited["passed_target"]
    config = S.read(HERE/"joint_selection.json")
    original = S.read(HERE/"joint_seal.json")
    assert original["selection_sha256"]==S.sha(HERE/"joint_selection.json")
    controls = {r["task"]:r for r in S.read(C.PARENT/"fusion_seal.json")["cases"] if r["endpoint"]=="native_ET"}
    params = {r["task"]:r for r in config["choices"]}
    frozen = S.read(C.PARENT/"fusion_protocol.json")["source_hashes"]
    ledger = []
    for entry in S.entries():
        task = entry["task"]
        ctrl = controls[task]
        assert S.sha(ctrl["path"])==ctrl["sha256"]
        with np.load(ctrl["path"],allow_pickle=False) as data:
            base,rows = data["probability"],data["source_rows"]
        beta = params[task]["beta"]
        if beta:
            root = C.PARENT/"private" if task=="psul" else S.N/"models_private"
            path = root/f"B3_{task}.joblib"
            if task!="psul":
                assert frozen[str(path)]==S.sha(path)
            with np.load(entry["query_path"],allow_pickle=False) as arrays:
                x = arrays["x"]
                assert np.array_equal(rows,arrays["source_rows"])
            rf = S.probabilities(S.joblib.load(path),x,entry["K"])
            base = (1.-beta)*base + beta*rf
        assert np.isfinite(base).all() and np.allclose(base.sum(1),1.)
        output = C.PRIVATE/f"{task}.joint_no_center.npz"
        assert not output.exists()
        np.savez_compressed(output,pred=base.argmax(1),rows=rows)
        ledger.append(dict(task=task,path=str(output),sha256=S.sha(output)))
    assert len(ledger)==23
    S.save(HERE/"joint_no_center_seal.json",dict(cases=ledger,main_seal_sha256=S.sha(HERE/"joint_seal.json")))


def score():
    seal = S.read(HERE/"joint_no_center_seal.json")
    assert seal["main_seal_sha256"]==S.sha(HERE/"joint_seal.json")
    full = {r["task"]:r for r in S.read(HERE/"joint_seal.json")["cases"]}
    path = Path(S.read(C.PARENT/"protocol.json")["truth_contract"])
    assert S.sha(path)==S.read(S.N/"preparation_freeze.json")["files"][str(path)]
    truth = S.read(path)
    records = []
    for c in seal["cases"]:
        task = c["task"]
        target = truth["clinical"] if task=="inhouse" else truth["external"][task]
        pairs = []
        for row in (c,full[task]):
            assert S.sha(row["path"])==row["sha256"]
            with np.load(row["path"],allow_pickle=False) as data:
                assert data["rows"].tolist()==target["source_rows"]
                y,p = A.recount(target,data["pred"].tolist(),task)
            pairs.append([a==b for a,b in zip(y,p,strict=True)])
        a,b = pairs
        records.append(dict(task=task,rows=len(a),trees_only=sum(a),full=sum(b),
                            corrected=sum(y and not x for x,y in zip(a,b,strict=True)),
                            lost=sum(x and not y for x,y in zip(a,b,strict=True))))
    ex = [r for r in records if r["task"]!="inhouse"]
    totals = {key:sum(r[key] for r in ex) for key in ("rows","trees_only","full","corrected","lost")}
    assert totals["full"]==1385 and totals["rows"]==1731
    assert totals["corrected"]-totals["lost"]==totals["full"]-totals["trees_only"]
    S.save(HERE/"joint_no_center_audit.json",dict(status="passed",cases=23,external=totals,
           clinical=next(r for r in records if r["task"]=="inhouse"), task_results=records,
           prediction_seal_sha256=S.sha(HERE/"joint_no_center_seal.json")))


if __name__=="__main__":
    C.check()
    globals()[sys.argv[1]]()
