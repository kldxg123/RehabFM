"""Independently tally the sealed set and compare the common target support groups."""
from collections import defaultdict
import csv
from pathlib import Path

import holdout as H
import study as S
import numpy as np

HERE = Path(__file__).resolve().parent


def paired_interval(deltas,groups):
    rng=np.random.default_rng(20261124)
    score=np.zeros(10000)
    size=np.zeros(len(score),dtype=int)
    for task in H.TARGETS:
        _,ix=np.unique(groups[task],return_inverse=True)
        n=np.bincount(ix)
        v=np.bincount(ix,weights=deltas[task])
        draw=rng.integers(len(n),size=(len(score),len(n)))
        score+=v[draw].sum(1)
        size+=n[draw].sum(1)
    return np.quantile(100*score/size,[.025,.975]).tolist()


def main():
    assert (HERE/"completed").exists()
    protocol=H.checked()
    audit=S.read(HERE/"audit_receipt.json")
    assert audit["status"]=="passed" and audit["predictions_recounted"]==216
    for name,digest in audit["safe_tables"].items():
        assert S.sha(HERE/name)==digest
    receipt=S.read(HERE/"source_training.json")
    assert receipt["status"]=="passed" and receipt["updates"]==5250
    assert set(receipt["task_updates"])==set(protocol["source_tasks"]) and len(receipt["task_updates"])==17
    assert not set(H.TARGETS)&set(receipt["task_updates"])
    assert min(receipt["task_updates"].values())>0 and sum(receipt["task_updates"].values())==5250
    assert S.sha(H.CKPT)==receipt["checkpoint_sha256"]
    seal=S.read(HERE/"prediction_seal.json")
    assert S.sha(HERE/"prediction_seal.json")==audit["prediction_seal_sha256"]
    assert seal["protocol_sha256"]==S.sha(HERE/"protocol.json")
    truth=S.read(S.read(H.C.PARENT/"protocol.json")["truth_contract"])["external"]

    old=H.C.PARENT.parent/"full_fixed_v1/statistical_fullfits_v1/training_private"
    support_comparison={}
    for entry in S.entries():
        t=entry["task"]
        if t not in H.TARGETS:
            continue
        with np.load(entry["training_path"],allow_pickle=False) as current:
            groups=current["group"]
        with np.load(old/f"{t}_training.npz",allow_pickle=False) as previous:
            past=previous["group"]
        support_comparison[t]=dict(previous_available_groups=len(np.unique(past)),
                                   current_available_groups=len(np.unique(groups)),
                                   same_metadata_group_set=set(past)==set(groups))
    rows={}
    for c in csv.DictReader((HERE/"Six_Source_By_Task.csv").open()):
        rows[c["task"],float(c["budget"]),int(c["seed"]),c["view"]]=(int(c["correct"]),int(c["total"]))
    scores={}
    for c in seal["cases"]:
        t=c["task"]
        key=t,c["budget"],c["seed"],c["view"]
        item=truth[t]
        assert S.sha(c["path"])==c["sha256"]
        with np.load(c["path"],allow_pickle=False) as z:
            p=z["pred"].tolist()
            assert z["rows"].tolist()==item["source_rows"]
        ok=[x==y for x,y in zip(p,item["truth"],strict=True)]
        assert (sum(ok),len(ok))==rows[key]
        scores[key]=np.asarray(ok,dtype=int)
    assert len(rows)==len(scores)==216
    paired=[]
    bootstrap_groups={t:truth[t]["group"] for t in H.TARGETS}
    for budget in H.BUDGETS:
        for view,base in (("H","S"),("H","random_H"),("F","S")):
            deltas=defaultdict(list)
            scores_by_seed=[]
            for seed in H.SEEDS:
                n=0
                for task in H.TARGETS:
                    a,b=scores[task,budget,seed,view],scores[task,budget,seed,base]
                    deltas[task].append(a-b)
                    n+=len(a)
                assert n==467
                scores_by_seed.append(sum(deltas[t][-1].sum() for t in H.TARGETS))
            mean_deltas={t:np.stack(v).mean(0) for t,v in deltas.items()}
            paired.append(dict(budget=budget,view=view,control=base,difference_correct_by_seed=[int(i) for i in scores_by_seed],
                               mean_delta_pp=float(100*np.mean(scores_by_seed)/467),
                               conditional_group_bootstrap95_pp=paired_interval(mean_deltas,bootstrap_groups)))
    S.save(HERE/"independent_verification.json",dict(status="passed",sealed_results_recounted=216,
           group_budgets_vs_old_study=support_comparison,paired=paired))


if __name__=="__main__":
    main()
