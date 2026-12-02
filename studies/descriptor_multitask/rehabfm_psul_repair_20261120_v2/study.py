"""All 23 tasks update one shared Transformer. Private arrays stay on school."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3",
                  PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
ROOT = Path(os.environ["REHABFM_STUDY_ROOT"])
R = ROOT / "full_fixed_v1"
N = R / "native_descriptor_v1"
O = Path(__file__).resolve().parent
PY = sys.executable
sys.path[:0] = [str(R), str(R / "vendor"), str(ROOT)]
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.feature_selection import SelectKBest, SelectPercentile, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits
from core_models import make_core

CANDIDATES = ["head", "H_ET", "H_ET20", "H_RF", "H_Ridge1", "H_Ridge100",
              "H_SVC1", "H_SVC10", "F_ET", "F_SVC10", "H_HGB"]
BLOCKS = 60
STEPS = 175


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def progress(stage, **fields):
    save(O / "progress.json", dict(stage=stage, pid=os.getpid(), unix=time.time(), **fields))


def entries():
    return read(O / "data_manifest.json")["entries"]


def check():
    for path, expected in read(O / "freeze.json")["files"].items():
        assert sha(path) == expected, path


def training(entry):
    with np.load(entry["training_path"], allow_pickle=False) as data:
        x = data["x"].astype(np.float32)
        y, group = data["y"].astype(np.int64), data["group"].astype(np.int64)
    assert x.shape == (entry["training_rows"], entry["features"]) and np.isfinite(x).all()
    assert set(y) <= set(range(entry["K"]))
    return x, y, group


def prepare():
    assert not (O / "freeze.json").exists()
    torch.set_num_threads(2)
    folder = O / "private"
    folder.mkdir(exist_ok=False)
    files = [Path(__file__), O / "data_manifest.json", O / "repair_receipt.json", O / "build_inputs.py",
             O / "controller.py", O / "fusion.py", O / "independent_check.py", R / "core_models.py",
             R / "vendor/rehabfm/model.py", R / "vendor/rehabfm/config.py"]
    report = []
    for entry in entries():
        assert sha(entry["training_path"]) == entry["training_sha256"]
        assert sha(entry["query_path"]) == entry["query_sha256"]
        files.extend([Path(entry["training_path"]), Path(entry["query_path"])])
        x, y, group = training(entry)
        folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=20261120).split(x, y, group))
        covered = []
        indices = {}
        for fold, (fit, val) in enumerate(folds):
            assert not set(group[fit]) & set(group[val])
            covered.extend(val.tolist())
            indices[f"fit{fold}"], indices[f"val{fold}"] = fit, val
        assert sorted(covered) == list(range(len(y)))
        fold_path = folder / f"{entry['task']}_folds.npz"
        np.savez_compressed(fold_path, **indices)
        files.append(fold_path)
        report.append(dict(task=entry["task"], training_records=len(y), training_groups=len(set(group)),
                           observed_classes=len(set(y)), K=entry["K"], descriptor_dimensions=x.shape[1]))
    policy = dict(status="frozen_before_neural_training", seed=0, backbone="one shared 3-layer 64-wide 4-head Transformer",
                  inputs="All legal native nonlearned descriptors; train-only ANOVA top1024 and scaling; shared 128-to64 patch projection, 8 descriptor tokens",
                  tasks=23, training_records=sum(entry["training_rows"] for entry in entries()),
                  labels="original per-task class axes; in-house 3 grouped classes",
                  losses=dict(weighted_cross_entropy=1, masked_descriptor_reconstruction=.1),
                  training="4 independent from-scratch models: three grouped validation folds then one full fit; each60x175 optimizer calls",
                  optimizer="AdamW lr0.0005 weight_decay0.01 clip1; 2%warmup cosine",
                  class_weights="inverse square root of fitting-split counts, mean normalized",
                  validation="3-fold StratifiedGroupKFold random_state20261120, preprocessing and main training exclude validation groups",
                  candidates=CANDIDATES,
                  large_pool_policy="H_SVC candidates unavailable when full training pool exceeds2500 records",
                  selection="per task pooled OOF record accuracy, then task balanced accuracy, then candidate order; compare best alone to equal mixture of best two",
                  primary="OOF-selected F/H readout or neural head; every input traverses shared model and all classifier views include learned F",
                  secondary=["uniform_H_ET","neural_head"],
                  fixed_endpoints="22 external1731 records and internal10patients (163records); all3x23 predictions sealed before scoring",
                  truth_contract=read(O / "data_manifest.json")["original_test_contract"],
                  qualifications="Previously exposed benchmark; source identity and archive version limitations retained; input-adapter expansion differs from old common-waveform architecture",
                  gpu="GPU3 for the same grouped validation folds; CPU for the same full-fit and inference as the historical v4",
                  repair="Only PSUL input descriptors replaced; labels, groups, folds and other tasks preserved")
    save(O / "protocol.json", policy)
    save(O / "training_coverage.json", report)
    files.append(O / "protocol.json")
    save(O / "freeze.json", dict(status="frozen", files={str(p):sha(p) for p in files}))
    progress("prepared")


class Unified(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.patch = nn.Linear(128,64)
        self.task = nn.Embedding(len(classes),64)
        nn.init.normal_(self.task.weight, std=.02)
        self.position = nn.Parameter(torch.randn(1,9,64)*.02)
        self.mask_token = nn.Parameter(torch.zeros(1,1,64))
        self.encoder = make_core("full").encoder
        self.norm = nn.LayerNorm(64)
        self.heads = nn.ModuleList(nn.Linear(256,k) for k in classes)
        self.decoder = nn.Linear(64,128)

    def forward(self, x, task, masking=False):
        chunks = x.reshape(-1,8,128)
        tokens = self.patch(chunks)
        mask = torch.rand(x.shape[0],8,device=x.device)<.15 if masking else torch.zeros(x.shape[0],8,device=x.device,dtype=torch.bool)
        tokens = torch.where(mask[:,:,None], self.mask_token, tokens)
        condition = self.task.weight[task][None,None,:].expand(len(x),1,64)
        encoded = self.norm(self.encoder(torch.cat([condition,tokens],1)+self.position))
        z, t = encoded[:,0], encoded[:,1:]
        f = torch.cat([z,t.mean(1),t.std(1,unbiased=False),t.max(1).values],1)
        return self.heads[task](f), f, self.decoder(t), mask


def encode(model, matrix, task, dev):
    feature, probability = [], []
    with torch.no_grad():
        for start in range(0,len(matrix),128):
            logits, f, _, _ = model(torch.tensor(matrix[start:start+128],device=dev),task)
            feature.append(f.cpu().numpy())
            probability.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(feature), np.concatenate(probability)


def fit_adapter(x, y):
    adapter = make_pipeline(SelectKBest(f_classif,k=min(1024,x.shape[1])),StandardScaler())
    with threadpool_limits(limits=2):
        z = adapter.fit_transform(x,y).astype(np.float32)
    z = np.clip(z,-8,8)
    return adapter, np.pad(z,((0,0),(0,1024-z.shape[1])))


def adapt(adapter,x):
    z = np.clip(adapter.transform(x).astype(np.float32),-8,8)
    return np.pad(z,((0,0),(0,1024-z.shape[1])))


def state_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_gpu(which):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="3"
    check()
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    folder = O / "private" / which
    folder.mkdir(exist_ok=False)
    packs, fits = [], []
    for entry in entries():
        x,y,g = training(entry)
        if which=="full":
            fit = np.arange(len(y))
        else:
            with np.load(O/"private"/f"{entry['task']}_folds.npz",allow_pickle=False) as data:
                fit = data[f"fit{which[-1]}"]
        adapter,zfit = fit_adapter(x[fit],y[fit])
        z = adapt(adapter,x)
        joblib.dump(adapter,folder/f"{entry['task']}_adapter.joblib",compress=3)
        packs.append((torch.tensor(zfit,device="cuda"),torch.tensor(y[fit],device="cuda")))
        fits.append(fit)
        np.savez_compressed(folder/f"{entry['task']}_adapted.npz",x=z,fit=fit)
        progress("input_adapter_fitting",run=which,task=entry["task"])
    model = Unified([entry["K"] for entry in entries()]).cuda()
    initial = state_digest(model)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    weights = []
    for (x,y),entry in zip(packs,entries()):
        counts = torch.bincount(y,minlength=entry["K"]).float()
        w = counts.clamp_min(1).rsqrt()
        w[counts==0] = 0
        w /= w[w>0].mean()
        weights.append(w)
    rng = np.random.default_rng(20261120)
    history, gradients = [], {entry["task"]:dict(updates=0,nonzero_encoder_gradient=0) for entry in entries()}
    start = time.time()
    calls = 0
    for block in range(BLOCKS):
        model.train()
        order = np.resize(rng.permutation(23),STEPS)
        loss_sum = 0.
        for task in order:
            task = int(task)
            x,y = packs[task]
            index = rng.choice(len(y),size=min(32,len(y)),replace=False)
            bx,by = x[index],y[index]
            s = calls/(BLOCKS*STEPS)
            factor = min(1.,(calls+1)/(BLOCKS*STEPS*.02))*.5*(1+math.cos(math.pi*s))
            opt.param_groups[0]["lr"] = .0005*factor
            opt.zero_grad(set_to_none=True)
            with sdpa_kernel(SDPBackend.MATH):
                logits,_,reconstructed,mask = model(bx,task,masking=True)
                ce = nn.functional.cross_entropy(logits,by,weight=weights[task])
                reconstruction = (reconstructed[mask]-bx.reshape(-1,8,128)[mask]).square().mean() if mask.any() else reconstructed.sum()*0
                loss = ce+.1*reconstruction
                assert torch.isfinite(loss)
                loss.backward()
            encoder_grad = sum(float(p.grad.detach().double().square().sum()) for p in model.encoder.parameters() if p.grad is not None)
            assert math.isfinite(encoder_grad) and encoder_grad>0
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(norm)
            opt.step()
            calls += 1
            gradients[entries()[task]["task"]]["updates"] += 1
            gradients[entries()[task]["task"]]["nonzero_encoder_gradient"] += 1
            loss_sum += float(loss.detach())
        state = dict(model=model.state_dict(),optimizer=opt.state_dict(),block=block+1,updates=calls,
                     classes=[entry["K"] for entry in entries()],rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        tmp = folder/f"checkpoint_b{block+1:03d}.tmp"
        torch.save(state,tmp)
        tmp.replace(folder/f"checkpoint_b{block+1:03d}.pt")
        history.append(dict(block=block+1,updates=calls,mean_loss=loss_sum/STEPS,seconds=time.time()-start))
        save(folder/"history.json",history)
        progress("shared_transformer_training",run=which,blocks_saved=block+1,updates=calls)
    assert calls==10500 and all(v["updates"]==v["nonzero_encoder_gradient"]>0 for v in gradients.values())
    final = folder/"checkpoint_b060.pt"
    final_hash = state_digest(model)
    saved = torch.load(final,map_location="cpu",weights_only=False)
    restored = Unified(saved["classes"])
    restored.load_state_dict(saved["model"],strict=True)
    restored_opt = torch.optim.AdamW(restored.parameters(),lr=.0005,weight_decay=.01)
    restored_opt.load_state_dict(saved["optimizer"])
    assert state_digest(restored)==final_hash!=initial
    for p,values in restored_opt.state.items():
        for key,value in values.items():
            if torch.is_tensor(value):
                assert torch.isfinite(value).all()
                if key in ("exp_avg","exp_avg_sq"):
                    assert value.shape==p.shape
    model.eval()
    for task,entry in enumerate(entries()):
        with np.load(folder/f"{entry['task']}_adapted.npz",allow_pickle=False) as data:
            f,prob = encode(model,data["x"],task,"cuda")
        assert np.isfinite(f).all() and f.shape==(entry["training_rows"],256)
        np.savez_compressed(folder/f"{entry['task']}_neural.npz",F=f,probability=prob)
    assert state_digest(model)==final_hash
    save(folder/"training_audit.json",dict(status="passed",updates=calls,blocks=60,tasks_with_encoder_gradients=gradients,
                                          checkpoint_sha256=sha(final),model_sha256=final_hash,
                                          full_model_and_optimizer_restoration=True,
                                          fixed_queries_used=False,wall_seconds=time.time()-start))


def allowed(entry):
    return [c for c in CANDIDATES if not (entry["training_rows"]>2500 and c in ("H_SVC1","H_SVC10"))]


def classifier(name, dimensions, y):
    if len(set(y))==1:
        return DummyClassifier(strategy="most_frequent")
    if name in ("H_ET","F_ET"):
        alg = ExtraTreesClassifier(n_estimators=300,max_features="sqrt",random_state=0,n_jobs=3)
    elif name=="H_ET20":
        alg = ExtraTreesClassifier(n_estimators=300,max_features=.2,random_state=0,n_jobs=3)
    elif name=="H_RF":
        alg = RandomForestClassifier(n_estimators=300,max_features="sqrt",random_state=0,n_jobs=3)
    elif "Ridge" in name:
        alg = RidgeClassifier(alpha=1 if name.endswith("1") else 100)
    elif "SVC" in name:
        alg = SVC(C=1 if name.endswith("1") else 10,kernel="rbf",gamma="scale",probability=True,random_state=0,cache_size=512)
    elif name=="H_HGB":
        native = dimensions-256
        selector = ColumnTransformer([
            ("native",SelectPercentile(f_classif,percentile=min(100,100*256/native)),list(range(native))),
            ("neural","passthrough",list(range(native,dimensions)))])
        return make_pipeline(selector,StandardScaler(),
                             HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,
                                 learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=0))
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(),alg)


def probabilities(estimator,x,K):
    final = estimator[-1] if hasattr(estimator,"steps") else estimator
    if hasattr(final,"n_jobs"):
        final.n_jobs = 1
    if hasattr(estimator,"predict_proba"):
        raw = estimator.predict_proba(x)
    else:
        scores = estimator.decision_function(x)
        if scores.ndim==1:
            scores = np.column_stack([-scores,scores])
        scores -= scores.max(1,keepdims=True)
        raw = np.exp(scores)
        raw /= raw.sum(1,keepdims=True)
    out = np.zeros((len(x),K))
    out[:,estimator.classes_.astype(int)] = raw
    assert np.isfinite(out).all()
    return out


def validation():
    from sklearn.metrics import balanced_accuracy_score
    check()
    selections = []
    for entry in entries():
        task = entry["task"]
        x,y,g = training(entry)
        candidates = allowed(entry)
        predictions = {name:np.zeros((len(y),entry["K"])) for name in candidates}
        for fold in range(3):
            folder = O/"private"/f"fold{fold}"
            assert read(folder/"training_audit.json")["status"]=="passed"
            with np.load(O/"private"/f"{task}_folds.npz",allow_pickle=False) as splits:
                fit,val = splits[f"fit{fold}"],splits[f"val{fold}"]
            with np.load(folder/f"{task}_neural.npz",allow_pickle=False) as features:
                F,head = features["F"],features["probability"]
            H = np.concatenate([x,F],1)
            predictions["head"][val] = head[val]
            for name in candidates:
                if name=="head":
                    continue
                progress("grouped_readout_validation",task=task,fold=fold,candidate=name)
                matrix = F if name.startswith("F_") else H
                estimator = classifier(name,matrix.shape[1],y[fit])
                with threadpool_limits(limits=3):
                    estimator.fit(matrix[fit],y[fit])
                    predictions[name][val] = probabilities(estimator,matrix[val],entry["K"])
        rankings = []
        for name in candidates:
            pred = predictions[name].argmax(1)
            rankings.append(dict(name=name,accuracy=float((pred==y).mean()),
                                 BA=float(balanced_accuracy_score(y,pred))))
        rankings.sort(key=lambda row:(-row["accuracy"],-row["BA"],CANDIDATES.index(row["name"])))
        best,second = rankings[:2]
        mixture = .5*(predictions[best["name"]]+predictions[second["name"]])
        mixed_pred = mixture.argmax(1)
        mixed_score = (float((mixed_pred==y).mean()),float(balanced_accuracy_score(y,mixed_pred)))
        selected = [best["name"],second["name"]] if mixed_score>(best["accuracy"],best["BA"]) else [best["name"]]
        np.savez_compressed(O/"private"/f"{task}_oof.npz",**predictions)
        selections.append(dict(task=task,selected=selected,rankings=rankings,
                               mixture_accuracy=mixed_score[0],mixture_BA=mixed_score[1],
                               selection_data="training_group_OOF_only"))
        save(O/"validation_selection.json",dict(status="in_progress",tasks=selections))
    save(O/"validation_selection.json",dict(status="frozen_before_fixed_predictions",tasks=selections))
    progress("validation_selection_frozen")


def infer():
    check()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(3)
    selection = read(O/"validation_selection.json")
    assert selection["status"]=="frozen_before_fixed_predictions"
    folders = {row["task"]:row["selected"] for row in selection["tasks"]}
    source = O/"private/full"
    saved = torch.load(source/"checkpoint_b060.pt",map_location="cpu",weights_only=False)
    model = Unified(saved["classes"]).to("cpu").eval()
    model.load_state_dict(saved["model"],strict=True)
    before = state_digest(model)
    output = O/"private/fixed"
    output.mkdir(exist_ok=False)
    ledger = []
    for task_index,entry in enumerate(entries()):
        task = entry["task"]
        progress("fixed_prediction_without_truth",task=task,sealed=len(ledger))
        x,y,g = training(entry)
        with np.load(source/f"{task}_neural.npz",allow_pickle=False) as data:
            F = data["F"]
        with np.load(entry["query_path"],allow_pickle=False) as data:
            xq,indices = data["x"],data["source_rows"]
        adapter = joblib.load(source/f"{task}_adapter.joblib")
        calls = []
        hook = model.encoder.register_forward_hook(lambda *args:calls.append(True))
        Fq,head = encode(model,adapt(adapter,xq),task_index,"cpu")
        hook.remove()
        assert calls and len(Fq)==entry["fixed_query_records"] and state_digest(model)==before
        H,Hq = np.concatenate([x,F],1),np.concatenate([xq,Fq],1)
        required = set(folders[task]+["H_ET"])
        predicted = {"head":head}
        artifacts = {}
        for name in sorted(required-{"head"}):
            matrix,q = (F,Fq) if name.startswith("F_") else (H,Hq)
            estimator = classifier(name,matrix.shape[1],y)
            with threadpool_limits(limits=3):
                estimator.fit(matrix,y)
                probability = probabilities(estimator,q,entry["K"])
                path = output/f"{task}_{name}.joblib"
                joblib.dump(estimator,path,compress=3)
                assert np.array_equal(probabilities(joblib.load(path),q,entry["K"]),probability)
            predicted[name] = probability
            artifacts[name] = dict(path=str(path),sha256=sha(path))
        selected = np.mean([predicted[name] for name in folders[task]],axis=0)
        feature_path = output/f"{task}_features.npz"
        np.savez_compressed(feature_path,Fq=Fq,Hq=Hq,head=head,source_rows=indices)
        for endpoint,probability in (("selected",selected),("uniform_H_ET",predicted["H_ET"]),("neural_head",head)):
            path = output/f"{task}_{endpoint}.npz"
            np.savez_compressed(path,prediction=probability.argmax(1),probability=probability,source_rows=indices)
            ledger.append(dict(task=task,endpoint=endpoint,K=entry["K"],path=str(path),sha256=sha(path),
                               features_path=str(feature_path),features_sha256=sha(feature_path),
                               selected=folders[task],models=artifacts,transformer_calls=len(calls)))
    assert len(ledger)==69
    save(O/"all_predictions_sealed.json",dict(status="all69_sealed_before_scoring",cases=ledger,
                                             validation_selection_sha256=sha(O/"validation_selection.json"),
                                             model_sha256=before))


def score():
    from sklearn.metrics import confusion_matrix,balanced_accuracy_score,f1_score
    check()
    seal = read(O/"all_predictions_sealed.json")
    assert seal["validation_selection_sha256"]==sha(O/"validation_selection.json")
    contract = read(read(O/"protocol.json")["truth_contract"])
    results = []
    for case in seal["cases"]:
        assert sha(case["path"])==case["sha256"] and sha(case["features_path"])==case["features_sha256"]
        with np.load(case["features_path"],allow_pickle=False) as data:
            Fq,Hq,head,indices = data["Fq"],data["Hq"],data["head"],data["source_rows"]
        names = case["selected"] if case["endpoint"]=="selected" else (["head"] if case["endpoint"]=="neural_head" else ["H_ET"])
        restored = []
        for name in names:
            if name=="head":
                restored.append(head)
            else:
                artifact = case["models"][name]
                assert sha(artifact["path"])==artifact["sha256"]
                estimator = joblib.load(artifact["path"])
                with threadpool_limits(limits=3):
                    restored.append(probabilities(estimator,Fq if name.startswith("F_") else Hq,case["K"]))
        probability = np.mean(restored,axis=0)
        pred = probability.argmax(1)
        with np.load(case["path"],allow_pickle=False) as saved:
            assert np.array_equal(probability,saved["probability"])
            assert np.array_equal(pred,saved["prediction"])
        task = case["task"]
        target = contract["clinical"] if task=="inhouse" else contract["external"][task]
        assert np.array_equal(indices,target["source_rows"])
        y = np.asarray(target["truth"])
        if task=="inhouse":
            groups = np.asarray(target["group"])
            yy,pp = [],[]
            for group in np.unique(groups):
                labels = np.unique(y[groups==group])
                assert len(labels)==1
                yy.append(labels[0])
                pp.append(np.bincount(pred[groups==group],minlength=case["K"]).argmax())
            y,pred = np.asarray(yy),np.asarray(pp)
        results.append(dict(task=task,endpoint=case["endpoint"],correct=int((pred==y).sum()),total=len(y),
                            accuracy=float((pred==y).mean()),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                            macro_f1=float(f1_score(y,pred,labels=np.arange(case["K"]),average="macro",zero_division=0)),
                            confusion=confusion_matrix(y,pred,labels=np.arange(case["K"])).tolist()))
    summary = []
    for endpoint in ("selected","uniform_H_ET","neural_head"):
        rows = [row for row in results if row["endpoint"]==endpoint and row["task"]!="inhouse"]
        c,n = sum(row["correct"] for row in rows),sum(row["total"] for row in rows)
        assert len(rows)==22 and n==1731
        clinical = next(row for row in results if row["endpoint"]==endpoint and row["task"]=="inhouse")
        summary.append(dict(endpoint=endpoint,correct=c,total=n,accuracy=c/n,clinical_correct=clinical["correct"],clinical_total=clinical["total"]))
    save(O/"audited_results.json",dict(status="passed_classifier_reload_and_confusion_recomputation",
                                      summary=summary,task_results=results,all23_tasks_train_shared_transformer=True))
    progress("completed",summary=summary)


def gpu_child(arguments,log):
    while True:
        memory = subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).strip()
        process = subprocess.check_output(["nvidia-smi","-i","3","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
        if int(memory)<=16 and not process and not (O/"HUMAN_PAUSE").exists():
            break
        progress("waiting_for_gpu3",requested=arguments)
        time.sleep(30)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "3"
    with Path(log).open("x") as stream:
        subprocess.run([PY,"-B","-u",str(Path(__file__)),*arguments],env=env,cwd=O,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def train_cpu(which):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    check()
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    pass  # CPU final-fit RNG uses torch.manual_seed(0)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    folder = O / "private" / which
    folder.mkdir(exist_ok=False)
    packs, fits = [], []
    for entry in entries():
        x,y,g = training(entry)
        if which=="full":
            fit = np.arange(len(y))
        else:
            with np.load(O/"private"/f"{entry['task']}_folds.npz",allow_pickle=False) as data:
                fit = data[f"fit{which[-1]}"]
        adapter,zfit = fit_adapter(x[fit],y[fit])
        z = adapt(adapter,x)
        joblib.dump(adapter,folder/f"{entry['task']}_adapter.joblib",compress=3)
        packs.append((torch.tensor(zfit,device="cpu"),torch.tensor(y[fit],device="cpu")))
        fits.append(fit)
        np.savez_compressed(folder/f"{entry['task']}_adapted.npz",x=z,fit=fit)
        progress("input_adapter_fitting",run=which,task=entry["task"])
    model = Unified([entry["K"] for entry in entries()]).to("cpu")
    initial = state_digest(model)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    weights = []
    for (x,y),entry in zip(packs,entries()):
        counts = torch.bincount(y,minlength=entry["K"]).float()
        w = counts.clamp_min(1).rsqrt()
        w[counts==0] = 0
        w /= w[w>0].mean()
        weights.append(w)
    rng = np.random.default_rng(20261120)
    history, gradients = [], {entry["task"]:dict(updates=0,nonzero_encoder_gradient=0) for entry in entries()}
    start = time.time()
    calls = 0
    for block in range(BLOCKS):
        model.train()
        order = np.resize(rng.permutation(23),STEPS)
        loss_sum = 0.
        for task in order:
            task = int(task)
            x,y = packs[task]
            index = rng.choice(len(y),size=min(32,len(y)),replace=False)
            bx,by = x[index],y[index]
            s = calls/(BLOCKS*STEPS)
            factor = min(1.,(calls+1)/(BLOCKS*STEPS*.02))*.5*(1+math.cos(math.pi*s))
            opt.param_groups[0]["lr"] = .0005*factor
            opt.zero_grad(set_to_none=True)
            with sdpa_kernel(SDPBackend.MATH):
                logits,_,reconstructed,mask = model(bx,task,masking=True)
                ce = nn.functional.cross_entropy(logits,by,weight=weights[task])
                reconstruction = (reconstructed[mask]-bx.reshape(-1,8,128)[mask]).square().mean() if mask.any() else reconstructed.sum()*0
                loss = ce+.1*reconstruction
                assert torch.isfinite(loss)
                loss.backward()
            encoder_grad = sum(float(p.grad.detach().double().square().sum()) for p in model.encoder.parameters() if p.grad is not None)
            assert math.isfinite(encoder_grad) and encoder_grad>0
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(norm)
            opt.step()
            calls += 1
            gradients[entries()[task]["task"]]["updates"] += 1
            gradients[entries()[task]["task"]]["nonzero_encoder_gradient"] += 1
            loss_sum += float(loss.detach())
        state = dict(model=model.state_dict(),optimizer=opt.state_dict(),block=block+1,updates=calls,
                     classes=[entry["K"] for entry in entries()],rng=torch.get_rng_state(),cuda_rng=None)
        tmp = folder/f"checkpoint_b{block+1:03d}.tmp"
        torch.save(state,tmp)
        tmp.replace(folder/f"checkpoint_b{block+1:03d}.pt")
        history.append(dict(block=block+1,updates=calls,mean_loss=loss_sum/STEPS,seconds=time.time()-start))
        save(folder/"history.json",history)
        progress("shared_transformer_training",run=which,blocks_saved=block+1,updates=calls)
    assert calls==10500 and all(v["updates"]==v["nonzero_encoder_gradient"]>0 for v in gradients.values())
    final = folder/"checkpoint_b060.pt"
    final_hash = state_digest(model)
    saved = torch.load(final,map_location="cpu",weights_only=False)
    restored = Unified(saved["classes"])
    restored.load_state_dict(saved["model"],strict=True)
    restored_opt = torch.optim.AdamW(restored.parameters(),lr=.0005,weight_decay=.01)
    restored_opt.load_state_dict(saved["optimizer"])
    assert state_digest(restored)==final_hash!=initial
    for p,values in restored_opt.state.items():
        for key,value in values.items():
            if torch.is_tensor(value):
                assert torch.isfinite(value).all()
                if key in ("exp_avg","exp_avg_sq"):
                    assert value.shape==p.shape
    model.eval()
    for task,entry in enumerate(entries()):
        with np.load(folder/f"{entry['task']}_adapted.npz",allow_pickle=False) as data:
            f,prob = encode(model,data["x"],task,"cpu")
        assert np.isfinite(f).all() and f.shape==(entry["training_rows"],256)
        np.savez_compressed(folder/f"{entry['task']}_neural.npz",F=f,probability=prob)
    assert state_digest(model)==final_hash
    save(folder/"training_audit.json",dict(status="passed",updates=calls,blocks=60,tasks_with_encoder_gradients=gradients,
                                          checkpoint_sha256=sha(final),model_sha256=final_hash,
                                          full_model_and_optimizer_restoration=True,
                                          fixed_queries_used=False,wall_seconds=time.time()-start))



if __name__ == "__main__":
    action = sys.argv[1]
    if action == "prepare":
        prepare()
    elif action == "train_gpu":
        train_gpu(sys.argv[2])
    elif action == "train_cpu":
        train_cpu(sys.argv[2])
    elif action == "infer":
        infer()
    else:
        raise ValueError(action)
