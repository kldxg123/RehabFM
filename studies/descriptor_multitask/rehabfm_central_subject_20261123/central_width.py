"""Compare train-only designs with a minimum central probability weight of 60%."""
import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "rehabfm_psul_repair_20261120_v2"
sys.path.insert(0, str(PARENT))
import study as S
from statistical_baselines import model as native_model
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import confusion_matrix


WIDTHS = {"distilled": (1024,128)}
FOLDS = ("fold0", "fold1", "fold2")
BLOCKS = 30
STEPS = 175
SEED = 0
MIX = (.60, .75, .90, 1.)
READOUTS = ("head", "F_ET", "F_Ridge", "F_SVC10", "reconstructed_ET", "reconstructed_Ridge")
IDENTITY = {"head":"identity_Ridge", "F_ET":"identity_ET", "F_Ridge":"identity_Ridge",
            "F_SVC10":"identity_SVC10", "reconstructed_ET":"identity_ET",
            "reconstructed_Ridge":"identity_Ridge"}
PRIVATE = HERE/"private"
PREVIOUS = HERE.parent/"rehabfm_central_width_20261123"
TEACHER = HERE.parent/"rehabfm_central_distill_20261123"
N_TOKENS = 8


def cross_subject_contrast(feature, labels, groups):
    other = groups[:,None]!=groups[None,:]
    positives = other & (labels[:,None]==labels[None,:])
    active = positives.any(1)
    if not active.any():
        return feature.sum()*0.,0
    f = nn.functional.normalize(feature,dim=1)
    sim = (f @ f.T)[active]/.15
    good = positives[active]
    denominator = torch.logsumexp(sim.masked_fill(~other[active],-torch.inf),dim=1)
    log_positive = sim.masked_fill(~good,0.).sum(1)/good.sum(1)
    return (denominator-log_positive).mean(),int(active.sum())


class FusionMLP(nn.Module):
    def __init__(self, width, token_count):
        super().__init__()
        total = width*token_count
        self.delta = nn.Sequential(nn.LayerNorm(width),nn.Flatten(1),
                nn.Linear(total,192),nn.GELU(),nn.Dropout(.1),nn.Linear(192,total))

    def forward(self, tokens):
        return tokens + self.delta(tokens).reshape_as(tokens)


class Central(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        n, d = WIDTHS[width]
        self.block_size = n//N_TOKENS
        self.patch = nn.Linear(self.block_size, d)
        self.task = nn.Embedding(len(classes), d)
        nn.init.normal_(self.task.weight, std=.02)
        self.position = nn.Parameter(torch.randn(1, N_TOKENS+1, d)*.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.encoder = nn.ModuleList(FusionMLP(d,N_TOKENS+1) for _ in range(3))
        self.residual_scale = nn.Parameter(torch.full((3,),.10))
        self.norm = nn.LayerNorm(d)
        self.features = nn.Sequential(nn.Linear(4*d,256),nn.GELU())
        self.heads = nn.ModuleList(nn.Linear(256, k) for k in classes)
        self.decoder = nn.Linear(d, self.block_size)
        for linear in (self.patch,self.decoder):
            nn.init.eye_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, x, task, masking=False):
        blocks = x.reshape(-1, N_TOKENS, self.block_size)
        tokens = self.patch(blocks)
        mask = torch.rand(tokens.shape[:2], device=x.device) < .15 if masking else None
        if mask is not None:
            tokens = torch.where(mask[:, :, None], self.mask_token, tokens)
        condition = self.task.weight[task][None,None,:].expand(len(x), 1, -1)
        state = torch.cat([condition,tokens],1)+self.position
        for scale,layer in zip(self.residual_scale,self.encoder,strict=True):
            state = state + scale*(layer(state)-state)
        u = self.norm(state)
        t = u[:,1:]
        f = self.features(torch.cat([u[:,0], t.mean(1), t.std(1, unbiased=False), t.max(1).values], 1))
        return self.heads[task](f), f, self.decoder(state[:,1:]), mask


def fit_adapter(x, y, count):
    adapter = make_pipeline(SelectKBest(f_classif, k=min(count,x.shape[1])), StandardScaler())
    adapter.fit(x,y)
    return adapter


def adapt(adapter, x, count):
    z = np.clip(adapter.transform(x).astype(np.float32), -8, 8)
    return np.pad(z, ((0,0),(0,count-z.shape[1])))


def split(entry, run, n):
    if run == "full":
        return np.arange(n), None
    with np.load(PARENT/"private"/f"{entry['task']}_folds.npz", allow_pickle=False) as data:
        return data[f"fit{run[-1]}"], data[f"val{run[-1]}"]


def prepare():
    S.check()
    assert not (HERE/"protocol.json").exists()
    assert (TEACHER/"teacher_completion.txt").read_text().strip().endswith("\t0")
    PRIVATE.mkdir(mode=0o700, exist_ok=False)
    assert S.read(PREVIOUS/"independent_audit.json")["status"]=="passed"
    (PRIVATE/"statistical_oof").symlink_to(PREVIOUS/"private/statistical_oof",target_is_directory=True)
    seal = S.read(PARENT/"fusion_seal.json")
    assert len(seal["cases"]) == 115
    files = [HERE/"central_width.py",TEACHER/"teacher.py",HERE/"overall.py",HERE/"overall_protocol.json",
             HERE/"gate.py",HERE/"gate_protocol.json",
             PARENT/"data_manifest.json", PARENT/"freeze.json", PARENT/"fusion_seal.json",
             PARENT/"protocol.json",PREVIOUS/"independent_audit.json"]
    for run in (*FOLDS,"full"):
        stamp = TEACHER/"teacher"/run/"receipt.json"
        receipt = S.read(stamp)
        assert receipt["status"]=="passed" and len(receipt["tasks"])==23
        assert receipt["teacher_script_sha256"]==S.sha(TEACHER/"teacher.py")
        files.append(stamp)
    files.extend(PREVIOUS/"private/statistical_oof"/f"{e['task']}.npy" for e in S.entries())
    S.save(HERE/"protocol.json", dict(script_and_input_hashes={str(f):S.sha(f) for f in files},
           widths=WIDTHS, optimizer_steps=BLOCKS*STEPS, seed=SEED, arms=list(WIDTHS),
           fold_names=FOLDS, test_architecture_selector="macro of external task OOF selection accuracies",
           minimum_shared_probability_weight=min(MIX), alpha_candidates=MIX, readouts=READOUTS,
           task_local_fallback="ExtraTrees native descriptors",
           central_readouts="Use only backbone output. Decoder reconstruction is learned and receives no direct raw-input skip.",
           dense_features=256, feature_tokens=N_TOKENS, encoder="shared_residual_descriptor_MLP",
           teacher_soft_loss=.5, teacher_temperature=2.,
           cross_subject_supervised_contrastive_weight=.10, contrastive_temperature=.15,
           visible_reconstruction_weight=1., no_raw_skip=True,
           identity_control_on_same_adapted_inputs=True,
           fixed_accuracy_target_correct=1385, external_records=1731))


def check():
    protocol = S.read(HERE/"protocol.json")
    for path, expected in protocol["script_and_input_hashes"].items():
        assert S.sha(path)==expected


def readout(kind, matrix, y, query, k):
    if kind == "head":
        raise ValueError("head already trained")
    if kind.endswith("Ridge") and len(np.unique(y)) > 1:
        alg = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.))
    else:
        candidate = "F_SVC10" if kind.endswith("SVC10") else "F_ET"
        alg = S.classifier(candidate, matrix.shape[1], y)
    alg.fit(matrix,y)
    return S.probabilities(alg, query, k)


def branch_predictions(model, entry, idx, adapter, x, fit, y, query, width, with_identity=False):
    model.eval()
    def encode(values):
        head, feature, reconstructed = [], [], []
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for i in range(0,len(values),128):
                batch = torch.from_numpy(values[i:i+128])
                logits,f,r,_ = model(batch,idx)
                head.append(logits.softmax(1).numpy())
                feature.append(f.numpy())
                reconstructed.append(r.flatten(1).numpy())
        return tuple(np.concatenate(p) for p in (head,feature,reconstructed))
    z, zq = adapt(adapter,x[fit],width),adapt(adapter,query,width)
    _, f, r = encode(z)
    head, fq, rq = encode(zq)
    p = {"head":head}
    for name in READOUTS[1:]:
        if name == "F_SVC10" and entry["training_rows"] > 2500:
            continue
        a,b = (np.column_stack((r,f)), np.column_stack((rq,fq))) if name.startswith("reconstructed_") else (f,fq)
        p[name] = readout(name, a,y[fit],b,entry["K"])
    if with_identity:
        for name in sorted({IDENTITY[name] for name in p}):
            p[name] = readout(name,z,y[fit],zq,entry["K"])
    assert all(np.isfinite(v).all() and np.allclose(v.sum(1),1.) for v in p.values())
    return p


def train(width, run):
    check()
    entries = S.entries()
    n,_ = WIDTHS[width]
    folder = PRIVATE/f"{width}_{run}"
    folder.mkdir(exist_ok=False)
    packs = []
    soft = S.read(TEACHER/"teacher"/run/"receipt.json")
    for entry in entries:
        x,y,g = S.training(entry)
        fit,val = split(entry,run,len(y))
        assert val is None or not set(g[fit]) & set(g[val])
        adapter = fit_adapter(x[fit],y[fit],n)
        S.joblib.dump(adapter,folder/f"{entry['task']}.joblib",compress=3)
        z = torch.from_numpy(adapt(adapter,x[fit],n))
        label = torch.from_numpy(y[fit])
        counts = torch.bincount(label,minlength=entry["K"]).float()
        weights = counts.clamp_min(1).rsqrt()
        weights[counts==0] = 0
        weights /= weights[weights>0].mean()
        teacher = None
        if soft is not None:
            path = TEACHER/"teacher"/run/f"{entry['task']}.npz"
            assert S.sha(path)==soft["tasks"][entry["task"]]["sha256"]
            with np.load(path,allow_pickle=False) as archive:
                assert np.array_equal(archive["fit"],fit)
                p = torch.from_numpy(archive["probability"].astype(np.float32)).clamp_min(1e-7).sqrt()
            teacher = p/p.sum(1,keepdim=True)
        group = torch.from_numpy(g[fit])
        packs.append((z,label,weights,teacher,group))
    classes = [e["K"] for e in entries]
    torch.manual_seed(SEED)
    model = Central(width,classes).train()
    start_digest = S.state_digest(model)
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    rng = np.random.default_rng(20261120)
    calls = 0
    visits = [0]*len(entries)
    contrast_anchors = [0]*len(entries)
    start = time.monotonic()
    with sdpa_kernel(SDPBackend.MATH):
        for block in range(BLOCKS):
            order = np.resize(rng.permutation(len(entries)), STEPS)
            for idx in order:
                idx = int(idx)
                x,y,w,teacher,group = packs[idx]
                sample = rng.choice(len(y),min(32,len(y)),replace=False)
                bx,by = x[sample],y[sample]
                lr = .0005*min(1.,(calls+1)/(BLOCKS*STEPS*.02))*.5*(1+math.cos(math.pi*calls/(BLOCKS*STEPS)))
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                logits,feature,reconstructed,mask = model(bx,idx,masking=True)
                ce = nn.functional.cross_entropy(logits,by,weight=w)
                squared = (reconstructed-bx.reshape(reconstructed.shape)).square().mean(2)
                masked = squared[mask].mean() if mask.any() else squared.sum()*0.
                visible = squared[~mask].mean() if (~mask).any() else squared.sum()*0.
                loss = ce + .10*masked + visible
                if teacher is not None:
                    kd = -(teacher[sample]*(logits/2.).log_softmax(1)).sum(1).mean()
                    loss = loss + .5*4.*kd
                contrast,anchors = cross_subject_contrast(feature,by,group[sample])
                loss = loss + .10*contrast
                assert torch.isfinite(loss)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
                assert torch.isfinite(norm) and norm>0
                opt.step()
                calls += 1
                visits[idx] += 1
                contrast_anchors[idx] += anchors
            print(width,run,block+1,calls,flush=True)
    assert calls==BLOCKS*STEPS and all(visits)
    assert sum(contrast_anchors)>0
    path = folder/"model.pt"
    torch.save(dict(classes=classes, model=model.state_dict()),path)
    restored = restore(width,run)
    assert S.state_digest(restored)==S.state_digest(model)!=start_digest
    S.save(folder/"training.json",dict(status="passed",steps=calls, wall_seconds=time.monotonic()-start,
           tasks={entry["task"]:c for entry,c in zip(entries,visits)},sha256=S.sha(path),
           contrastive_anchors={entry["task"]:c for entry,c in zip(entries,contrast_anchors)},
           parameters=sum(p.numel() for p in model.parameters())))
    if run == "full":
        return
    for idx,entry in enumerate(entries):
        x,y,_ = S.training(entry)
        fit,val = split(entry,run,len(y))
        adapter = S.joblib.load(folder/f"{entry['task']}.joblib")
        p = branch_predictions(restored,entry,idx,adapter,x,fit,y,x[val],n)
        np.savez_compressed(folder/f"{entry['task']}_oof.npz", validation=val, **p)


def restore(width,run):
    state = torch.load(PRIVATE/f"{width}_{run}"/"model.pt", map_location="cpu", weights_only=True)
    model = Central(width,state["classes"])
    model.load_state_dict(state["model"],strict=True)
    return model.eval()


def stats_oof():
    check()
    directory = PRIVATE/"statistical_oof"
    directory.mkdir(exist_ok=False)
    for entry in S.entries():
        task = entry["task"]
        x,y,g = S.training(entry)
        prob = np.full((len(y),entry["K"]),np.nan)
        for run in FOLDS:
            fit,val = split(entry,run,len(y))
            assert not set(g[fit]) & set(g[val])
            clf = native_model("B4")
            clf[-1].n_jobs = 3
            clf.fit(x[fit],y[fit])
            prob[val] = S.probabilities(clf,x[val],entry["K"])
        assert np.isfinite(prob).all()
        np.save(directory/f"{task}.npy",prob,allow_pickle=False)
        print(task, flush=True)


def select():
    check()
    candidates = {}
    for width in WIDTHS:
        selected = []
        for entry in S.entries():
            task = entry["task"]
            _, y, _ = S.training(entry)
            stats = np.load(PRIVATE/"statistical_oof"/f"{task}.npy",allow_pickle=False)
            master = {}
            for run in FOLDS:
                with np.load(PRIVATE/f"{width}_{run}"/f"{task}_oof.npz",allow_pickle=False) as file:
                    val = file["validation"]
                    _, expected = split(entry,run,len(y))
                    assert np.array_equal(val,expected)
                    for name in file.files:
                        if name=="validation":
                            continue
                        master.setdefault(name,np.full_like(stats,np.nan))[val] = file[name]
            assert all(np.isfinite(p).all() for p in master.values())
            def accuracy(p):
                return int(np.sum(p.argmax(1)==y))
            def logloss(p):
                return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1.)).mean())
            choices = []
            pure = []
            for name, middle in master.items():
                for alpha in MIX:
                    p = alpha*middle + (1.-alpha)*stats
                    item = (accuracy(p), -logloss(p), alpha, -READOUTS.index(name), name)
                    choices.append(item)
                    if alpha == 1.:
                        pure.append(item)
            correct,_,alpha,_,name = max(choices)
            pure_correct,_,_,_,pure_name = max(pure)
            selected.append(dict(task=task,name=name,alpha=alpha,correct=correct,n=len(y),
                                 central_only_name=pure_name,central_only_correct=pure_correct,
                                 statistics_correct=accuracy(stats)))
        candidates[width] = selected
    means = {width: float(np.mean([row["correct"]/row["n"] for row in rows if row["task"]!="inhouse"]))
             for width,rows in candidates.items()}
    S.save(HERE/"selection.json",dict(status="frozen_before_fixed_inference",
           selected_variant=max(means,key=means.get), macro_training_oof_means=means, variants=candidates))


def infer():
    check()
    selection = S.read(HERE/"selection.json")
    assert selection["status"] == "frozen_before_fixed_inference"
    old = S.read(PARENT/"fusion_seal.json")
    reference = {r["task"]:r for r in old["cases"] if r["endpoint"]=="native_ET"}
    receipts = S.read(PARENT/"fusion_protocol.json")["source_hashes"]
    rows = []
    for width,names in selection["variants"].items():
        audits = [S.read(PRIVATE/f"{width}_{run}"/"training.json") for run in (*FOLDS,"full")]
        assert all(r["status"]=="passed" and r["steps"]==BLOCKS*STEPS for r in audits)
        assert S.sha(PRIVATE/f"{width}_full"/"model.pt")==audits[-1]["sha256"]
        neural = restore(width,"full")
        for idx,(entry,cfg) in enumerate(zip(S.entries(),names,strict=True)):
            task = entry["task"]
            assert task==cfg["task"] and cfg["alpha"]>=.60
            print(width,task,flush=True)
            x,y,_ = S.training(entry)
            with np.load(entry["query_path"],allow_pickle=False) as q:
                xq,ix = q["x"],q["source_rows"]
            adapter = S.joblib.load(PRIVATE/f"{width}_full"/f"{task}.joblib")
            p = branch_predictions(neural,entry,idx,adapter,x,np.arange(len(y)),y,xq,WIDTHS[width][0],
                                   with_identity=True)
            base = (PARENT/"private" if task=="psul" else S.N/"models_private")/f"B4_{task}.joblib"
            if task!="psul":
                assert S.sha(base)==receipts[str(base)]
            statistics = S.probabilities(S.joblib.load(base), xq,entry["K"])
            prior = reference[task]
            assert S.sha(prior["path"])==prior["sha256"]
            with np.load(prior["path"],allow_pickle=False) as locked:
                assert np.array_equal(statistics,locked["probability"]) and np.array_equal(ix,locked["source_rows"])
            alpha = cfg["alpha"]
            for arm,probs in (("central60",alpha*p[cfg["name"]]+(1.-alpha)*statistics),
                              ("central100",p[cfg["central_only_name"]]),
                              ("matched_without_encoder",alpha*p[IDENTITY[cfg["name"]]]+(1.-alpha)*statistics)):
                path = PRIVATE/f"{width}.{task}.{arm}.npz"
                assert not path.exists()
                np.savez_compressed(path,pred=probs.argmax(1),source_rows=ix)
                rows.append(dict(variant=width,task=task,arm=arm,path=str(path),sha256=S.sha(path)))
    assert len(rows)==69
    S.save(HERE/"prediction_seal.json",dict(cases=rows,selection_sha256=S.sha(HERE/"selection.json")))


def score():
    check()
    seal = S.read(HERE/"prediction_seal.json")
    assert seal["selection_sha256"]==S.sha(HERE/"selection.json")
    truth_path = Path(S.read(PARENT/"protocol.json")["truth_contract"])
    assert S.sha(truth_path)==S.read(S.N/"preparation_freeze.json")["files"][str(truth_path)]
    truth = S.read(truth_path)
    results = []
    for r in seal["cases"]:
        task = r["task"]
        key = truth["clinical"] if task=="inhouse" else truth["external"][task]
        assert S.sha(r["path"])==r["sha256"]
        with np.load(r["path"],allow_pickle=False) as a:
            assert np.array_equal(a["source_rows"],key["source_rows"])
            pred = a["pred"]
        labels = np.asarray(key["truth"])
        if task=="inhouse":
            g = np.asarray(key["group"])
            pred = np.array([np.bincount(pred[g==i]).argmax() for i in np.unique(g)])
            labels = np.array([np.unique(labels[g==i]).item() for i in np.unique(g)])
        confusion = confusion_matrix(labels,pred)
        assert confusion.sum()==len(labels) and confusion.trace()==(labels==pred).sum()
        results.append(dict(variant=r["variant"],task=task,arm=r["arm"],correct=int(confusion.trace()),total=len(labels)))
    selection = S.read(HERE/"selection.json")
    summaries = []
    for width in WIDTHS:
        for arm in ("central60","central100","matched_without_encoder"):
            matches = [r for r in results if r["variant"]==width and r["arm"]==arm]
            ext = [r for r in matches if r["task"]!="inhouse"]
            internal = next(r for r in matches if r["task"]=="inhouse")
            n,c = sum(r["total"] for r in ext),sum(r["correct"] for r in ext)
            assert n==1731 and internal["total"]==10
            rows = selection["variants"][width]
            weights = [r["alpha"] for r in rows] if arm!="central100" else [1.]*len(rows)
            if arm=="matched_without_encoder":
                weights = [0.]*len(rows)
            summaries.append(dict(variant=width,arm=arm,external_correct=c,external_total=n,
                                  external_accuracy=c/n,internal_correct=internal["correct"],
                                  internal_total=10,min_central_weight=min(weights),mean_central_weight=float(np.mean(weights)),
                                  selected_before_fixed=width==selection["selected_variant"]))
    for name,rows in (("Width_Summary.csv",summaries),("Width_By_Task.csv",results)):
        with (HERE/name).open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    S.save(HERE/"audit_receipt.json",dict(status="passed", predictions_recounted=len(results), no_raw_bypass=True,
           width_summary_sha256=S.sha(HERE/"Width_Summary.csv"), width_task_sha256=S.sha(HERE/"Width_By_Task.csv"),
           selection_sha256=S.sha(HERE/"selection.json"), prediction_seal_sha256=S.sha(HERE/"prediction_seal.json")))


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","train","stats_oof","select","infer","score"))
    parser.add_argument("width",nargs="?",choices=tuple(WIDTHS))
    parser.add_argument("run",nargs="?",choices=(*FOLDS,"full"))
    args = parser.parse_args()
    if args.action=="train":
        train(args.width,args.run)
    else:
        globals()[args.action]()
