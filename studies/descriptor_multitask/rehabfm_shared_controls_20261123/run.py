"""CPU controls on corrected descriptors. All private tensors stay on school."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                  OPENBLAS_NUM_THREADS="3", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "rehabfm_psul_repair_20261120_v2"
sys.path.insert(0, str(PARENT))
import study as S
import fusion
from rtdl_revisiting_models import FTTransformer, ResNet
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from scipy.optimize import minimize
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

PRIVATE = HERE / "private"
TARGETS = ("gaitpdb", "ulimb", "inhouse")
MODELS = ("shared", "independent", "shared_mlp", "resnet", "ft_transformer")
TRAIN_MODES = MODELS[1:] + ("source_excluded",)
UPSTREAM = "e3ed46cac38568785289d8fa16b8cfa585bde27e"


class SharedMLP(S.Unified):
    def __init__(self, classes):
        super().__init__(classes)
        self.encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(576, 160), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(160, 576), nn.Unflatten(1, (9, 64)),
        )


class Tabular(nn.Module):
    def __init__(self, mode, classes):
        super().__init__()
        if mode == "resnet":
            self.encoder = ResNet(d_in=1024, d_out=256, n_blocks=2,
                                  d_block=128, d_hidden=None, d_hidden_multiplier=2,
                                  dropout1=.15, dropout2=0.)
        else:
            self.encoder = FTTransformer(
                n_cont_features=1024, cat_cardinalities=[], d_out=256,
                n_blocks=2, d_block=32, attention_n_heads=4, attention_dropout=.2,
                ffn_d_hidden=None, ffn_d_hidden_multiplier=4/3, ffn_dropout=.1,
                residual_dropout=0., linformer_kv_compression_ratio=1/32,
                linformer_kv_compression_sharing="headwise",
            )
        self.heads = nn.ModuleList([nn.Linear(256, classes)])
        self.mode = mode

    def forward(self, x, task, masking=False):
        features = self.encoder(x) if self.mode == "resnet" else self.encoder(x, None)
        return self.heads[task](features), features, None, None


def create(mode, classes):
    if mode == "shared_mlp":
        return SharedMLP(classes)
    if mode in ("resnet", "ft_transformer"):
        assert len(classes) == 1
        return Tabular(mode, classes[0])
    return S.Unified(classes)


def restore(path, mode):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = create(mode, state["classes"])
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def status(stage, **kwargs):
    S.save(HERE / "progress.json", dict(stage=stage, unix=time.time(), **kwargs))


def frozen_files():
    shared = PARENT / "private/full"
    files = [HERE / name for name in ("run.py", "rtdl_revisiting_models.py", "LICENSE")]
    files += [PARENT / name for name in ("freeze.json", "protocol.json", "study.py", "fusion.py",
                                       "data_manifest.json", "validation_selection.json",
                                       "all_predictions_sealed.json", "fusion_protocol.json")]
    files += [shared / "checkpoint_b060.pt", shared / "training_audit.json"]
    for entry in S.entries():
        task = entry["task"]
        files += [shared / f"{task}_adapted.npz", shared / f"{task}_adapter.joblib",
                  shared / f"{task}_neural.npz", PARENT / "private" / f"{task}_oof.npz"]
    return {str(path): S.sha(path) for path in files}


def check_files():
    S.check()
    assert S.read(HERE / "protocol.json")["sha256"] == frozen_files()


def prepare():
    assert not (HERE / "protocol.json").exists()
    S.check()
    training = S.read(PARENT / "private/full/training_audit.json")
    assert training["status"] == "passed" and training["updates"] == 10500
    assert S.sha(PARENT / "private/full/checkpoint_b060.pt") == training["checkpoint_sha256"]
    PRIVATE.mkdir(mode=0o700, exist_ok=False)
    S.save(HERE / "protocol.json", dict(
        sha256=frozen_files(), device="cpu", seed=0, architecture_training_batches=10500,
        architecture_tasks=23, ft_tasks=TARGETS, upstream_commit=UPSTREAM,
        shared_inherited=True, common_readouts=["head", "F_ET", "H_ET"],
        paper_models_use_supervised_ce=True, no_retuning_using_fixed_labels=True,
        source_excluded_tasks=TARGETS, source_excluded_budget=10500,
        support_group_counts=[3, 5, 10], support_repeats=5, readout="L2 logistic C=1",
        support_condition="require all original labels in sampled training groups",
        heldout_task_token="average of source task embeddings after freeze",
        paper_stacking="shared weight simplex, cross-fitted record-level log loss",
    ))


def packs_for(entries):
    result = []
    for entry in entries:
        path = PARENT / "private/full" / f"{entry['task']}_adapted.npz"
        with np.load(path, allow_pickle=False) as data:
            x, fit = data["x"], data["fit"]
        _, y, _ = S.training(entry)
        assert np.array_equal(fit, np.arange(len(y))) and x.shape == (len(y), 1024)
        y = torch.from_numpy(y)
        counts = torch.bincount(y, minlength=entry["K"]).float()
        weights = counts.clamp_min(1).rsqrt()
        weights[counts == 0] = 0.
        weights /= weights[weights > 0].mean()
        result.append((torch.from_numpy(x), y, weights))
    return result


def learn(mode):
    check_files()
    entries = S.entries()
    if mode == "source_excluded":
        entries = [entry for entry in entries if entry["task"] not in TARGETS]
        assert len(entries) == 20
    single = mode in ("independent", "resnet", "ft_transformer")
    active = [i for i, entry in enumerate(entries)
              if mode != "ft_transformer" or entry["task"] in TARGETS]
    classes = [[entries[i]["K"]] for i in active] if single else [[entry["K"] for entry in entries]]
    models = []
    for k in classes:
        torch.manual_seed(0)
        models.append(create(mode, k).train())
    if mode == "independent":
        torch.manual_seed(0)
        initial_shared = S.Unified([entry["K"] for entry in entries])
        shared_state = initial_shared.state_dict()
        for i, model in zip(active, models):
            source = {key: value for key, value in shared_state.items()
                      if key != "task.weight" and not key.startswith("heads.")}
            source["task.weight"] = shared_state["task.weight"][i:i+1]
            for key in ("bias", "weight"):
                source[f"heads.0.{key}"] = shared_state[f"heads.{i}.{key}"]
            model.load_state_dict(source, strict=True)
    starts = [S.state_digest(model) for model in models]
    optimizers = [torch.optim.AdamW(
        model.encoder.make_parameter_groups() + [{"params": model.heads.parameters()}]
        if mode == "ft_transformer" else model.parameters(), lr=.0005, weight_decay=.01,
    ) for model in models]
    by_task = dict(zip(active, range(len(models)))) if single else dict.fromkeys(active, 0)
    packs = packs_for(entries)
    rng = np.random.default_rng(20261120)
    counts = dict.fromkeys(active, 0)
    started = time.monotonic()
    with sdpa_kernel(SDPBackend.MATH):
        for block in range(60):
            order = np.resize(rng.permutation(len(entries)), 175)
            for step, task in enumerate(order):
                task = int(task)
                x, y, weights = packs[task]
                index = rng.choice(len(y), min(32, len(y)), replace=False)
                if task not in by_task:
                    continue
                m = by_task[task]
                model, opt = models[m], optimizers[m]
                call = block * 175 + step
                factor = min(1., (call+1)/210) * .5 * (1+math.cos(math.pi*call/10500))
                for group in opt.param_groups:
                    group["lr"] = .0005 * factor
                bx, by = x[index], y[index]
                opt.zero_grad(set_to_none=True)
                logits, _, rec, mask = model(bx, 0 if single else task, masking=True)
                loss = nn.functional.cross_entropy(logits, by, weight=weights)
                if rec is not None and mask.any():
                    loss = loss + .1 * (rec[mask]-bx.reshape(-1,8,128)[mask]).square().mean()
                assert torch.isfinite(loss)
                loss.backward()
                assert torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), 1.))
                opt.step()
                counts[task] += 1
            status("training", mode=mode, blocks=block+1, updates=sum(counts.values()))
    assert all(value > 0 for value in counts.values())
    assert mode == "ft_transformer" or sum(counts.values()) == 10500
    if mode != "source_excluded":
        inherited = S.read(PARENT/"private/full/training_audit.json")["tasks_with_encoder_gradients"]
        assert all(counts[i] == inherited[entries[i]["task"]]["updates"] for i in active)
    names = [entries[i]["task"] for i in active] if single else ["joint"]
    artifacts = {}
    for name, k, model, initial in zip(names, classes, models, starts):
        path = PRIVATE / f"{mode}_{name}.pt"
        assert not path.exists()
        torch.save(dict(model=model.state_dict(), classes=k), path)
        assert S.state_digest(restore(path, mode)) == S.state_digest(model) != initial
        artifacts[name] = dict(sha256=S.sha(path), parameters=sum(p.numel() for p in model.parameters()))
    S.save(HERE / f"{mode}_training.json", dict(status="passed", wall_seconds=time.monotonic()-started,
               updates={entries[i]["task"]: n for i, n in counts.items()}, models=artifacts))


def readout(train, labels, query, k, kind):
    if kind == "logistic":
        alg = LogisticRegression(C=1., max_iter=1000)
    else:
        alg = S.classifier("F_ET", train.shape[1], labels)
    alg.fit(train, labels)
    return S.probabilities(alg, query, k)


def write_prediction(task, mode, endpoint, prob, rows, ledger):
    assert len(prob) == len(rows) and np.isfinite(prob).all()
    assert np.allclose(prob.sum(1), 1.)
    path = PRIVATE / f"{task}.{mode}.{endpoint}.npz"
    assert not path.exists()
    np.savez_compressed(path, prediction=prob.argmax(1), source_rows=rows)
    ledger.append(dict(task=task, mode=mode, endpoint=endpoint,
                       path=path.name, sha256=S.sha(path)))


def architecture(ledger):
    shared = restore(PARENT / "private/full/checkpoint_b060.pt", "shared")
    mlp = restore(PRIVATE / "shared_mlp_joint.pt", "shared_mlp")
    for i, entry in enumerate(S.entries()):
        task, k = entry["task"], entry["K"]
        status("fixed_predictions", task=task, mode="architecture")
        x, y, _ = S.training(entry)
        with np.load(entry["query_path"], allow_pickle=False) as raw:
            xq, rows = raw["x"], raw["source_rows"]
        folder = PARENT / "private/full"
        adapter = joblib.load(folder / f"{task}_adapter.joblib")
        u, uq = S.adapt(adapter, x), S.adapt(adapter, xq)
        modes = MODELS if task in TARGETS else MODELS[:-1]
        for mode in modes:
            if mode in ("shared", "shared_mlp"):
                model, head = (shared if mode == "shared" else mlp), i
            else:
                model, head = restore(PRIVATE / f"{mode}_{task}.pt", mode), 0
            f, _ = S.encode(model, u, head, "cpu")
            fq, prob = S.encode(model, uq, head, "cpu")
            write_prediction(task, mode, "head", prob, rows, ledger)
            write_prediction(task, mode, "F_ET", readout(f, y, fq, k, "et"), rows, ledger)
            h, hq = np.column_stack((u, f)), np.column_stack((uq, fq))
            write_prediction(task, mode, "adapted_H_ET", readout(h, y, hq, k, "et"), rows, ledger)
        write_prediction(task, "adapted_statistics", "S_ET", readout(u, y, uq, k, "et"), rows, ledger)


def source_transfer(ledger):
    pretrained = restore(PRIVATE / "source_excluded_joint.pt", "source_excluded")
    torch.manual_seed(0)
    random = S.Unified([e["K"] for e in S.entries() if e["task"] not in TARGETS]).eval()
    for model in (pretrained, random):
        with torch.no_grad():
            model.task.weight[0].copy_(model.task.weight.mean(dim=0))
    for entry in S.entries():
        task, k = entry["task"], entry["K"]
        if task not in TARGETS:
            continue
        x, y, g = S.training(entry)
        assert len(np.unique(y)) == k
        with np.load(entry["query_path"], allow_pickle=False) as raw:
            xq, rows = raw["x"], raw["source_rows"]
        for budget in (3, 5, 10):
            for repeat in range(5):
                status("fixed_predictions", task=task, mode="source_transfer", budget=budget, repeat=repeat)
                rng = np.random.default_rng(23_000 + 100 * budget + repeat)
                for _ in range(10000):
                    groups = rng.choice(np.unique(g), budget, replace=False)
                    support = np.isin(g, groups)
                    if len(np.unique(y[support])) == k:
                        break
                else:
                    raise ValueError(f"no all-class support for {task} at {budget} groups")
                adapter, u = S.fit_adapter(x[support], y[support])
                uq = S.adapt(adapter, xq)
                endpoint = f"transfer_{budget}_{repeat}"
                options = {"support_statistics": (u, uq)}
                for mode, model in (("random", random), ("source_pretrained", pretrained)):
                    f, _ = S.encode(model, u, 0, "cpu")
                    fq, _ = S.encode(model, uq, 0, "cpu")
                    options[f"{mode}_F"] = (f, fq)
                    options[f"{mode}_H"] = (np.column_stack((u, f)), np.column_stack((uq, fq)))
                for mode, (a, b) in options.items():
                    prob = readout(a, y[support], b, k, "logistic")
                    write_prediction(task, mode, endpoint, prob, rows, ledger)
                path = PRIVATE / f"{task}.{endpoint}.support.npz"
                np.savez_compressed(path, groups=groups, support=support)


def stacking(ledger):
    chosen = {r["task"]: r["selected"] for r in S.read(PARENT/"validation_selection.json")["tasks"]}
    verified = S.read(PARENT/"fusion_protocol.json")["source_hashes"]
    cases = {r["task"]: r for r in S.read(PARENT/"all_predictions_sealed.json")["cases"]
             if r["endpoint"] == "selected"}
    oof, truth = [], []
    for entry in S.entries():
        task = entry["task"]
        _, y, _ = S.training(entry)
        with np.load(PARENT/"private"/f"{task}_oof.npz", allow_pickle=False) as data:
            shared = np.mean([data[name] for name in chosen[task]], axis=0)
        path = (PARENT/"private/psul_stat_oof.npz" if task == "psul"
                else fusion.PREVIOUS_STATS/"private"/f"{task}_oof.npz")
        if task != "psul":
            assert S.sha(path) == verified[str(path)]
        with np.load(path, allow_pickle=False) as data:
            components = np.stack([shared, data["ET"], data["RF"]], axis=-1)
        assert np.allclose(components.sum(axis=1), 1.)
        oof.append(components[np.arange(len(y)), y])
        truth.append(len(y))
    observed = np.concatenate(oof)
    objective = lambda weights: -np.log(np.clip(observed @ weights, 1e-12, 1.)).mean()
    fit = minimize(objective, [1/3]*3, bounds=[(0., 1.)]*3, method="SLSQP",
                   constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                   options={"ftol": 1e-12})
    assert fit.success and np.isclose(fit.x.sum(), 1.)
    S.save(HERE/"stacking_weights.json", dict(weights=fit.x.tolist(),
           components=["shared_selected", "native_ET", "native_RF"],
           cross_fitted_training_rows=sum(truth), log_loss=objective(fit.x)))
    for entry in S.entries():
        task = entry["task"]
        shared, et, rf, rows = fusion.branches(entry, cases[task], verified)
        prob = np.stack([shared, et, rf], axis=-1) @ fit.x
        write_prediction(task, "super_learner_style", "stacking", prob, rows, ledger)


def infer():
    check_files()
    for mode in TRAIN_MODES:
        summary = S.read(HERE/f"{mode}_training.json")
        assert summary["status"] == "passed"
        for name, record in summary["models"].items():
            assert S.sha(PRIVATE/f"{mode}_{name}.pt") == record["sha256"]
    ledger = []
    architecture(ledger)
    source_transfer(ledger)
    stacking(ledger)
    assert len(ledger) == 556 and len({r["path"] for r in ledger}) == 556
    S.save(HERE/"prediction_seal.json", dict(protocol_sha256=S.sha(HERE/"protocol.json"), cases=ledger))


def smoke():
    for mode in TRAIN_MODES:
        model = create(mode, [3]).train()
        opt = torch.optim.AdamW(model.parameters())
        data = torch.randn(4, 1024)
        logits, features, _, _ = model(data, 0, masking=True)
        assert logits.shape == (4, 3) and features.shape == (4, 256)
        logits.square().mean().backward()
        assert torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
    print("synthetic forward and backward passed for five modes")


def score():
    check_files()
    seal = S.read(HERE/"prediction_seal.json")
    assert seal["protocol_sha256"] == S.sha(HERE/"protocol.json")
    for case in seal["cases"]:
        assert S.sha(PRIVATE/case["path"]) == case["sha256"]
    truth = S.read(S.read(PARENT/"protocol.json")["truth_contract"])
    entries = {e["task"]: e for e in S.entries()}
    records = []
    for case in seal["cases"]:
        task = case["task"]
        k = entries[task]["K"]
        key = truth["clinical"] if task == "inhouse" else truth["external"][task]
        with np.load(PRIVATE/case["path"], allow_pickle=False) as data:
            assert np.array_equal(data["source_rows"], key["source_rows"])
            pred = data["prediction"]
        y = np.asarray(key["truth"])
        assert pred.shape == y.shape
        if task == "inhouse":
            g = np.asarray(key["group"])
            if case["endpoint"].startswith("transfer_"):
                with np.load(PRIVATE/f"{task}.{case['endpoint']}.support.npz", allow_pickle=False) as data:
                    assert not set(g) & set(data["groups"])
            yy, pp = [], []
            for group in np.unique(g):
                match = g == group
                labels = np.unique(y[match])
                assert len(labels) == 1
                yy.append(labels[0])
                pp.append(np.bincount(pred[match], minlength=k).argmax())
            y, pred = np.asarray(yy), np.asarray(pp)
        matrix = confusion_matrix(y, pred, labels=np.arange(k))
        assert matrix.sum() == len(y) and matrix.trace() == (y == pred).sum()
        records.append(dict(task=task, mode=case["mode"], endpoint=case["endpoint"],
                            total=len(y), correct=int(matrix.trace()), confusion=matrix.tolist()))
    S.save(HERE/"aggregate_results.json", dict(status="scored", count=len(records), records=records,
           prediction_seal_sha256=S.sha(HERE/"prediction_seal.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "prepare", "infer", "score", *TRAIN_MODES))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.action in ("smoke", "prepare", "infer", "score"):
        globals()[args.action]()
    else:
        learn(args.action)
