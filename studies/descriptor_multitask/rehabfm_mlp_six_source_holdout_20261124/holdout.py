"""Train one shared MLP without the six frozen target sources and test supervised readout reuse."""
from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
HERE = Path(__file__).resolve().parent
LATEST = HERE.parent/"rehabfm_central_subject_20261123"
sys.path.insert(0,str(LATEST))
import central_width as C
import study as S
import numpy as np
from statistical_baselines import model as baseline
from threadpoolctl import threadpool_limits
import torch
from torch import nn

TARGETS = ("moveport","hsstroke","llmi","psul","mgposture","strokedepth")
SEEDS = (1101,2202,3303)
BUDGETS = (.25,.50,1.)
VIEWS = ("S","F","H","random_H")
BLOCKS = 30
STEPS = 175
PRIVATE = HERE/"private"
CKPT = PRIVATE/"source_only_rehabfm.pt"


def prepare():
    assert not (HERE/"protocol.json").exists()
    prior = S.read(HERE.parent/"framework_revision_20261031/freeze.json")
    assert tuple(prior["tasks"])==TARGETS and tuple(prior["seeds"])==SEEDS and tuple(prior["fractions"])==BUDGETS
    entries = S.entries()
    source = [e for e in entries if e["task"] not in TARGETS]
    assert len(source)==17 and sum(e["fixed_query_records"] for e in entries if e["task"] in TARGETS)==467
    assert S.read(LATEST/"joint_audit.json")["passed_target"]
    PRIVATE.mkdir(mode=0o700)
    selected = [Path(__file__),LATEST/"central_width.py",LATEST/"protocol.json",
                C.PARENT/"data_manifest.json",C.TEACHER/"teacher/full/receipt.json"]
    S.save(HERE/"protocol.json",dict(status="frozen_before_training",excluded_targets=TARGETS,
        source_tasks=[e["task"] for e in source],target_testing_records=467,steps=BLOCKS*STEPS,
        groups= "same nested group prefixes as prior study; ceil(budget * number of training groups)",
        seeds=SEEDS,budgets=BUDGETS,views=VIEWS,expected_predictions=216,
        target_condition="mean of the seventeen learned source task embeddings; no target gradient",
        inputs="fixed corrected native descriptors; target 1024-column adapter fit on selected training groups only",
        comparison="S original native descriptors, F frozen learned 256-dimensional features, H S+F, random_H S+random F",
        all_views_same_readout="300-tree ExtraTrees; same groups and random seed",
        fixed_benchmark_historically_exposed=True,files={str(p):S.sha(p) for p in selected}))


def checked():
    protocol = S.read(HERE/"protocol.json")
    for path,want in protocol["files"].items():
        assert S.sha(path)==want
    return protocol


def fit_source():
    spec = checked()
    sources = [e for e in S.entries() if e["task"] in spec["source_tasks"]]
    assert len(sources)==17 and not set(e["task"] for e in sources)&set(TARGETS)
    teacher_dir = C.TEACHER/"teacher/full"
    teacher_receipt = S.read(teacher_dir/"receipt.json")
    assert teacher_receipt["status"]=="passed" and teacher_receipt["nested_outer_groups_excluded"]
    packs = []
    for e in sources:
        path = Path(e["training_path"])
        assert S.sha(path)==e["training_sha256"]
        x,y,g = S.training(e)
        adapter = C.fit_adapter(x,y,1024)
        x = torch.from_numpy(C.adapt(adapter,x,1024))
        y,g = torch.from_numpy(y),torch.from_numpy(g)
        counts = torch.bincount(y,minlength=e["K"]).float()
        weights = counts.clamp_min(1).rsqrt()
        weights[counts==0] = 0
        weights /= weights[weights>0].mean()
        source_teacher = teacher_dir/f"{e['task']}.npz"
        assert S.sha(source_teacher)==teacher_receipt["tasks"][e["task"]]["sha256"]
        with np.load(source_teacher,allow_pickle=False) as data:
            assert np.array_equal(data["fit"],np.arange(len(y)))
            p = torch.from_numpy(data["probability"].astype(np.float32)).clamp_min(1e-7).sqrt()
        packs.append((x,y,g,weights,p/p.sum(1,keepdim=True)))
    classes = [e["K"] for e in sources]
    torch.manual_seed(0)
    model = C.Central("distilled",classes).train()
    before = S.state_digest(model)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    rng = np.random.default_rng(20261120)
    updates = 0
    seen = np.zeros(len(packs),dtype=int)
    for block in range(BLOCKS):
        order = np.resize(rng.permutation(len(packs)),STEPS)
        for idx in order:
            x,y,g,w,teacher = packs[idx]
            ii = rng.choice(len(y),min(32,len(y)),replace=False)
            bx,by = x[ii],y[ii]
            opt.param_groups[0]["lr"] = .0005*min(1.,(updates+1)/(BLOCKS*STEPS*.02))*.5*(
                1+math.cos(math.pi*updates/(BLOCKS*STEPS)))
            opt.zero_grad(set_to_none=True)
            logits,f,rec,mask = model(bx,int(idx),masking=True)
            squared = (rec-bx.reshape(rec.shape)).square().mean(2)
            masked = squared[mask].mean() if mask.any() else squared.sum()*0.
            visible = squared[~mask].mean() if (~mask).any() else squared.sum()*0.
            kd = -(teacher[ii]*(logits/2.).log_softmax(1)).sum(1).mean()
            contrast,_ = C.cross_subject_contrast(f,by,g[ii])
            loss = nn.functional.cross_entropy(logits,by,weight=w)+.10*masked+visible+2.*kd+.10*contrast
            assert torch.isfinite(loss)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(norm) and norm>0
            opt.step()
            updates += 1
            seen[idx] += 1
        print("source_training",block+1,updates,flush=True)
    assert updates==5250 and (seen>0).all() and S.state_digest(model)!=before
    torch.save(dict(classes=classes,model=model.state_dict(),source_tasks=spec["source_tasks"]),CKPT)
    restored = C.Central("distilled",classes)
    restored.load_state_dict(torch.load(CKPT,map_location="cpu",weights_only=True)["model"],strict=True)
    assert S.state_digest(restored)==S.state_digest(model)
    S.save(HERE/"source_training.json",dict(status="passed",updates=updates,
           task_updates={e["task"]:int(n) for e,n in zip(sources,seen,strict=True)},
           checkpoint_sha256=S.sha(CKPT),source_training_records=sum(len(b[0]) for b in packs),
           target_records_used_in_backbone_stage=0))


def encode(model, x):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+128]),0)[1].numpy()
                               for i in range(0,len(x),128)])


def support(g,seed,budget):
    group = np.random.default_rng(seed).permutation(np.unique(g))
    return np.flatnonzero(np.isin(g,group[:math.ceil(len(group)*budget)]))


def infer():
    spec = checked()
    receipt = S.read(HERE/"source_training.json")
    assert receipt["checkpoint_sha256"]==S.sha(CKPT)
    payload = torch.load(CKPT,map_location="cpu",weights_only=True)
    assert payload["source_tasks"]==spec["source_tasks"]
    center = C.Central("distilled",payload["classes"]).eval()
    center.load_state_dict(payload["model"],strict=True)
    torch.manual_seed(0)
    random = C.Central("distilled",payload["classes"]).eval()
    for m in (center,random):
        with torch.no_grad():
            m.task.weight[0].copy_(m.task.weight.mean(0))
    initial = S.state_digest(center)
    cases = []
    for e in S.entries():
        task = e["task"]
        if task not in TARGETS:
            continue
        print("adaptation",task,flush=True)
        assert S.sha(e["training_path"])==e["training_sha256"]
        assert S.sha(e["query_path"])==e["query_sha256"]
        x,y,g = S.training(e)
        with np.load(e["query_path"],allow_pickle=False) as data:
            xq,rows = data["x"],data["source_rows"]
        for seed in SEEDS:
            for budget in BUDGETS:
                ix = support(g,seed,budget)
                xt,yt = x[ix],y[ix]
                adapter = C.fit_adapter(xt,yt,1024)
                at,aq = C.adapt(adapter,xt,1024),C.adapt(adapter,xq,1024)
                f,fq = encode(center,at),encode(center,aq)
                r,rq = encode(random,at),encode(random,aq)
                views = dict(S=(xt,xq),F=(f,fq),H=(np.column_stack((xt,f)),np.column_stack((xq,fq))),
                             random_H=(np.column_stack((xt,r)),np.column_stack((xq,rq))))
                for view,(a,b) in views.items():
                    clf = baseline("B4")
                    clf.set_params(extratreesclassifier__random_state=seed,extratreesclassifier__n_jobs=3)
                    clf.fit(a,yt)
                    pred=clf.predict(b)
                    path=PRIVATE/f"{task}_{seed}_{int(100*budget)}_{view}.npz"
                    assert not path.exists()
                    np.savez_compressed(path,pred=pred,rows=rows,support=ix)
                    cases.append(dict(task=task,seed=seed,budget=budget,view=view,
                              training_groups=len(np.unique(g[ix])),available_groups=len(np.unique(g)),
                              path=str(path),sha256=S.sha(path)))
    assert S.state_digest(center)==initial and len(cases)==216
    S.save(HERE/"prediction_seal.json",dict(cases=cases,protocol_sha256=S.sha(HERE/"protocol.json")))


def score():
    checked()
    seal=S.read(HERE/"prediction_seal.json")
    assert seal["protocol_sha256"]==S.sha(HERE/"protocol.json")
    p=Path(S.read(C.PARENT/"protocol.json")["truth_contract"])
    assert S.sha(p)==S.read(S.N/"preparation_freeze.json")["files"][str(p)]
    truth=S.read(p)
    entries={e["task"]:e for e in S.entries() if e["task"] in TARGETS}
    group = {}
    for task,e in entries.items():
        with np.load(e["training_path"],allow_pickle=False) as tr:
            group[task]=tr["group"].tolist()
        assert not set(group[task]) & set(truth["external"][task]["group"])
    task_rows, predictions = [], {}
    for row in seal["cases"]:
        t=row["task"]
        target=truth["external"][t]
        assert S.sha(row["path"])==row["sha256"]
        with np.load(row["path"],allow_pickle=False) as data:
            assert data["rows"].tolist()==target["source_rows"]
            assert np.array_equal(data["support"],support(group[t],row["seed"],row["budget"]))
            pred=data["pred"]
        y=np.asarray(target["truth"])
        assert (0<=pred).all() and (pred<entries[t]["K"]).all() and pred.shape==y.shape
        ok=pred==y
        k=entries[t]["K"]
        assert np.bincount(y*k+pred,minlength=k*k).reshape(k,k).trace()==ok.sum()
        predictions[row["budget"],row["seed"],row["view"],t]=ok
        task_rows.append(dict(task=t,budget=row["budget"],seed=row["seed"],view=row["view"],
                         correct=int(ok.sum()),total=len(ok),training_groups=row["training_groups"],
                         available_groups=row["available_groups"]))
    totals=[]
    for f in BUDGETS:
        for seed in SEEDS:
            base=np.concatenate([predictions[f,seed,"S",t] for t in TARGETS])
            assert len(base)==467
            for view in VIEWS:
                use=np.concatenate([predictions[f,seed,view,t] for t in TARGETS])
                totals.append(dict(budget=f,seed=seed,view=view,correct=int(use.sum()),total=len(use),
                              gained_vs_S=int((use&~base).sum()),lost_vs_S=int((base&~use).sum())))
    files={}
    for name,rows in (("Six_Source_By_Task.csv",task_rows),("Six_Source_Summary.csv",totals)):
        with (HERE/name).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        files[name]=S.sha(HERE/name)
    S.save(HERE/"audit_receipt.json",dict(status="passed",predictions_recounted=len(task_rows),
        verified_target_train_test_metadata_groups_disjoint=True,training=S.read(HERE/"source_training.json"),
        prediction_seal_sha256=S.sha(HERE/"prediction_seal.json"),safe_tables=files))


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=3):
        globals()[sys.argv[1]]()
