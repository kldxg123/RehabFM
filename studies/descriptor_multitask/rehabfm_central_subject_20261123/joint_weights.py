"""Use per-task fallback while enforcing 60% central weight over all external rows."""
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import sys

import central_width as C
import study as S
import fusion
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import torch

HERE = Path(__file__).resolve().parent
ALPHAS = tuple(i/10 for i in range(11))
TREE_FRACTIONS = (0.,.25,.5,1.)


def second_oof(task):
    p = (C.PARENT/"private/psul_stat_oof.npz" if task=="psul"
         else fusion.PREVIOUS_STATS/"private"/f"{task}_oof.npz")
    if task!="psul":
        recorded = S.read(C.PARENT/"fusion_protocol.json")["source_hashes"]
        assert S.sha(p)==recorded[str(p)]
    with np.load(p,allow_pickle=False) as arrays:
        return arrays["RF"],S.sha(p)


def choices(entry, width):
    task = entry["task"]
    _,y,_ = S.training(entry)
    stats = np.load(C.PRIVATE/"statistical_oof"/f"{task}.npy",allow_pickle=False)
    rf,rf_sha = second_oof(task)
    assert np.isfinite(rf).all() and rf.shape==stats.shape
    tree_choices = [(beta,(1.-beta)*stats+beta*rf) for beta in TREE_FRACTIONS]
    originals = {}
    for run in C.FOLDS:
        with np.load(C.PRIVATE/f"{width}_{run}"/f"{task}_oof.npz",allow_pickle=False) as z:
            _,val = C.split(entry,run,len(y))
            assert np.array_equal(val,z["validation"])
            for key in z.files:
                if key!="validation":
                    originals.setdefault(key,np.full_like(stats,np.nan))[val] = z[key]
    assert all(np.isfinite(p).all() for p in originals.values())
    def metrics(prob):
        return (float((prob.argmax(1)==y).mean()),
                float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-12,1.)).mean()))
    variants = [((name,),(1.,),p) for name,p in originals.items()]
    for first,second in combinations(originals,2):
        for w in (.25,.5,.75):
            variants.append(((first,second),(w,1.-w),w*originals[first]+(1.-w)*originals[second]))
    best = []
    for alpha in ALPHAS:
        value = []
        for beta,trees in tree_choices:
            for pair,weights,middle in variants:
                acc,loss = metrics(alpha*middle+(1.-alpha)*trees)
                value.append(dict(task=task,readouts=pair,readout_weights=weights,alpha=alpha,
                                  beta=beta,rf_oof_sha256=rf_sha,accuracy=acc,loss=loss))
        best.append(max(value,key=lambda o:(o["accuracy"],-o["loss"],-len(o["readouts"]))))
    return best


def select():
    C.check()
    assert not (HERE/"joint_selection.json").exists()
    width = S.read(HERE/"selection.json")["selected_variant"]
    ext, clinic, counts = [], None, []
    for entry in S.entries():
        candidates = choices(entry,width)
        if entry["task"]=="inhouse":
            clinic = max(candidates,key=lambda o:(o["accuracy"],-o["loss"],o["alpha"]))
        else:
            ext.append(candidates)
            counts.append(entry["fixed_query_records"])
    assert sum(counts)==1731 and len(ext)==22 and clinic is not None
    options = [x for variants in ext for x in variants]
    weights = np.repeat(counts,len(ALPHAS))
    objective = np.asarray([-r["accuracy"]+1e-7*r["loss"] for r in options])*weights
    alpha = np.asarray([r["alpha"] for r in options])
    task_masks = np.repeat(np.eye(22),len(ALPHAS),axis=1)
    frame = np.concatenate((task_masks,(alpha*weights)[None,:]),axis=0)
    want = np.r_[np.ones(22),.60*sum(counts)]
    max_values = np.r_[np.ones(22),sum(counts)]
    best = milp(objective,integrality=np.ones(len(options)),bounds=Bounds(0,1),
                constraints=LinearConstraint(frame,want,max_values))
    assert best.success
    selected = [x for x,flag in zip(options,best.x,strict=True) if flag>.5]
    assert len({x["task"] for x in selected})==22
    mean = np.dot([r["alpha"] for r in selected],counts)/sum(counts)
    assert mean>=.60
    S.save(HERE/"joint_selection.json",dict(width=width,expected_external_rows=1731,
           record_weighted_central_weight=float(mean), protocol_sha256=S.sha(HERE/"joint_protocol.json"),
           training_selection_sha256=S.sha(HERE/"selection.json"), choices=selected+[clinic],
           status="frozen_before_own_fixed_inference"))


def infer():
    C.check()
    selected = S.read(HERE/"joint_selection.json")
    assert selected["protocol_sha256"]==S.sha(HERE/"joint_protocol.json")
    assert selected["training_selection_sha256"]==S.sha(HERE/"selection.json")
    width = selected["width"]
    model = C.restore(width,"full")
    reference = {r["task"]:r for r in S.read(C.PARENT/"fusion_seal.json")["cases"] if r["endpoint"]=="native_ET"}
    native_hash = S.read(C.PARENT/"fusion_protocol.json")["source_hashes"]
    choices_by_task = {r["task"]:r for r in selected["choices"]}
    ledger = []
    for i,e in enumerate(S.entries()):
        task = e["task"]
        print(task, flush=True)
        config = choices_by_task[task]
        assert config["rf_oof_sha256"]==second_oof(task)[1]
        source = reference[task]
        assert S.sha(source["path"])==source["sha256"]
        with np.load(source["path"],allow_pickle=False) as z:
            base,ix = z["probability"],z["source_rows"]
        x,y,_ = S.training(e)
        with np.load(e["query_path"],allow_pickle=False) as z:
            xq = z["x"]
            assert np.array_equal(ix,z["source_rows"])
        beta = config["beta"]
        if beta>0.:
            root=(C.PARENT/"private" if task=="psul" else S.N/"models_private")
            path=root/f"B3_{task}.joblib"
            if task!="psul":
                assert S.sha(path)==native_hash[str(path)]
            rf = S.probabilities(S.joblib.load(path),xq,e["K"])
            base = (1.-beta)*base + beta*rf
        alpha = config["alpha"]
        p = ablated = base
        if alpha>0:
            adaptor = S.joblib.load(C.PRIVATE/f"{width}_full"/f"{task}.joblib")
            cand = C.branch_predictions(model,e,i,adaptor,x,np.arange(len(y)),y,xq,C.WIDTHS[width][0],
                                        with_identity=True)
            rw = config["readout_weights"]
            central = np.average([cand[name] for name in config["readouts"]],axis=0,weights=rw)
            p = alpha*central+(1.-alpha)*base
            identity = np.average([cand[C.IDENTITY[name]] for name in config["readouts"]],axis=0,weights=rw)
            ablated = alpha*identity+(1.-alpha)*base
        path = C.PRIVATE/f"{task}.joint.npz"
        assert not path.exists() and np.allclose(p.sum(1),1.)
        np.savez_compressed(path,pred=p.argmax(1),identity=ablated.argmax(1),rows=ix)
        ledger.append(dict(task=task,path=str(path),sha256=S.sha(path)))
    assert len(ledger)==23
    S.save(HERE/"joint_seal.json",dict(selection_sha256=S.sha(HERE/"joint_selection.json"),cases=ledger))


def score():
    C.check()
    seal = S.read(HERE/"joint_seal.json")
    assert seal["selection_sha256"]==S.sha(HERE/"joint_selection.json")
    truth_path = Path(S.read(C.PARENT/"protocol.json")["truth_contract"])
    assert S.sha(truth_path)==S.read(S.N/"preparation_freeze.json")["files"][str(truth_path)]
    truth = S.read(truth_path)
    report = []
    weights = {r["task"]:r["alpha"] for r in S.read(HERE/"joint_selection.json")["choices"]}
    for c in seal["cases"]:
        task = c["task"]
        key = truth["clinical"] if task=="inhouse" else truth["external"][task]
        assert S.sha(c["path"])==c["sha256"]
        with np.load(c["path"],allow_pickle=False) as z:
            p,control = z["pred"],z["identity"]
            assert z["rows"].tolist()==key["source_rows"]
        y = np.asarray(key["truth"])
        if task=="inhouse":
            g = np.asarray(key["group"])
            p = np.asarray([np.bincount(p[g==i]).argmax() for i in np.unique(g)])
            control = np.asarray([np.bincount(control[g==i]).argmax() for i in np.unique(g)])
            y = np.asarray([np.unique(y[g==i]).item() for i in np.unique(g)])
        report.append(dict(task=task,total=len(y),correct=int((p==y).sum()),
                           without_encoder_correct=int((control==y).sum()),central_weight=weights[task]))
    ext = [r for r in report if r["task"]!="inhouse"]
    clinic = next(r for r in report if r["task"]=="inhouse")
    n = sum(r["total"] for r in ext)
    acc = sum(r["correct"] for r in ext)
    mean = sum(r["central_weight"]*r["total"] for r in ext)/n
    assert n==1731 and clinic["total"]==10 and mean>=.60
    with (HERE/"Joint_By_Task.csv").open("x",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    S.save(HERE/"joint_receipt.json",dict(status="passed",external_correct=acc,external_total=n,
           external_without_encoder_correct=sum(r["without_encoder_correct"] for r in ext),
           internal_correct=clinic["correct"],internal_total=10,
           internal_without_encoder_correct=clinic["without_encoder_correct"],
           external_record_weighted_central_weight=mean, tasks_with_majority_central=sum(r["central_weight"]>.5 for r in report),
           central_weight_by_task_mean=float(np.mean(list(weights.values()))),
           task_summary_sha256=S.sha(HERE/"Joint_By_Task.csv"), predictions_sealed=len(report)))


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    globals()[sys.argv[1]]()


