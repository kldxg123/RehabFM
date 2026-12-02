"""Re-fit the PSUL statistical branches and rerun the previous v4 comparison."""
from pathlib import Path

import study as S
from statistical_baselines import model as baseline

O = Path(__file__).resolve().parent
PREVIOUS_STATS = O.parent / "rehabfm_unified_native_20261120_v3_latefusion"
PREVIOUS_SHARED = O.parent / "rehabfm_unified_native_20261120_v2_cpu"
NAMES = (("ET", "B4"), ("RF", "B3"))
GRID = [(a, b) for a in (.05, .1, .15, .2, .25, .35, .5, .75, 1)
        for b in (0., .25, .5, .75, 1.)]
ENDPOINTS = ("global", "adaptive", "equal_residual", "same_statistical_mix", "native_ET")


def prepare_statistical_inputs():
    previous_native = S.read(S.N / "data_manifest.json")
    previous = {e["task"]: e for e in previous_native["entries"]}
    files = {}
    for entry in S.entries():
        task = entry["task"]
        if task == "psul":
            continue
        assert entry == previous[task]
        for filename in [PREVIOUS_STATS / "private" / f"{task}_oof.npz",
                         *(S.N / "models_private" / f"{arm}_{task}.joblib" for _, arm in NAMES)]:
            files[str(filename)] = S.sha(filename)
    training_freeze = S.read(S.N / "training_source_freeze.json")
    audit = S.read(S.N / "independent_training_audit.json")
    assert audit["status"] == "passed"
    native_estimator_hashes = {row["key"]: row["model_sha256"] for row in audit["checks"]}
    for name, digest in files.items():
        if name.endswith(".joblib"):
            assert native_estimator_hashes[Path(name).stem] == digest
    S.save(O / "fusion_protocol.json", dict(
        primary="adaptive", comparators=ENDPOINTS, alpha_beta_grid=GRID,
        source_selection="Same v4 training-group OOF selection and penalties; all weights refitted",
        inherited_only_unchanged_statistical_branches=True,
        rebuilt_psul_fits={"OOF": 6, "full": 2}, source_hashes=files,
        prior_native_fit_receipt=S.sha(S.N / "training_source_freeze.json"),
        prior_statistical_classifiers_audited=len(training_freeze["files"]) > 0))
    x, y, _ = S.training(next(e for e in S.entries() if e["task"] == "psul"))
    output = {}
    for name, arm in NAMES:
        probability = S.np.zeros((len(y), 2))
        with S.np.load(O / "private/psul_folds.npz", allow_pickle=False) as folds:
            for fold in range(3):
                fit, val = folds[f"fit{fold}"], folds[f"val{fold}"]
                estimator = baseline(arm)
                estimator[-1].n_jobs = 3
                with S.threadpool_limits(limits=3):
                    estimator.fit(x[fit], y[fit])
                    probability[val] = S.probabilities(estimator, x[val], 2)
        output[name] = probability
        estimator = baseline(arm)
        estimator[-1].n_jobs = 3
        with S.threadpool_limits(limits=3):
            estimator.fit(x, y)
        S.joblib.dump(estimator, O / "private" / f"{arm}_psul.joblib", compress=3)
    S.np.savez_compressed(O / "private/psul_stat_oof.npz", **output)


def mixture(shared, et, rf, a, b):
    return a * shared + (1-a) * ((1-b)*et + b*rf)


def select():
    previous = S.read(O / "fusion_protocol.json")["source_hashes"]
    chosen = {r["task"]: r["selected"] for r in S.read(O / "validation_selection.json")["tasks"]}
    per_task, all_scores = {}, dict.fromkeys(GRID, 0.)
    for entry in S.entries():
        task = entry["task"]
        _, y, _ = S.training(entry)
        with S.np.load(O / "private" / f"{task}_oof.npz", allow_pickle=False) as data:
            shared = S.np.mean([data[name] for name in chosen[task]], axis=0)
        source = (O / "private/psul_stat_oof.npz" if task == "psul"
                  else PREVIOUS_STATS / "private" / f"{task}_oof.npz")
        if task != "psul":
            assert S.sha(source) == previous[str(source)]
        with S.np.load(source, allow_pickle=False) as data:
            et, rf = data["ET"], data["RF"]
        scores = {pair: float((mixture(shared, et, rf, *pair).argmax(1) == y).mean()) for pair in GRID}
        per_task[task] = scores
        if task != "inhouse":
            for pair, value in scores.items():
                all_scores[pair] += entry["fixed_query_records"] * value / 1731
    a, b = max(GRID, key=lambda pair: (all_scores[pair], -pair[0], -pair[1]))
    def distance(pair):
        return abs(pair[0]-a) + abs(pair[1]-b)
    adaptive = {task: max(GRID, key=lambda pair: (scores[pair]-.02*distance(pair),
                -distance(pair), -pair[0], -pair[1])) for task, scores in per_task.items()}
    return dict(global_weights=[a, b], adaptive={task: list(pair) for task, pair in adaptive.items()})


def branches(entry, case, prior):
    task = entry["task"]
    assert S.sha(case["path"]) == case["sha256"]
    with S.np.load(case["path"], allow_pickle=False) as data:
        shared, indices = data["probability"], data["source_rows"]
    with S.np.load(entry["query_path"], allow_pickle=False) as data:
        assert S.np.array_equal(data["source_rows"], indices)
        x = data["x"]
    probabilities = []
    for _, arm in NAMES:
        path = ((O / "private") if task == "psul" else (S.N / "models_private")) / f"{arm}_{task}.joblib"
        if task != "psul":
            assert S.sha(path) == prior[str(path)]
        estimator = S.joblib.load(path)
        with S.threadpool_limits(limits=3):
            probabilities.append(S.probabilities(estimator, x, entry["K"]))
    return shared, *probabilities, indices


def endpoints(shared, et, rf, task, selection):
    return dict(global_=mixture(shared, et, rf, *selection["global_weights"]),
                adaptive=mixture(shared, et, rf, *selection["adaptive"][task]),
                equal_residual=mixture(shared, et, rf, .1, .5),
                same_statistical_mix=mixture(shared, et, rf, 0., selection["adaptive"][task][1]),
                native_ET=et)


def iterate(selection):
    prior = S.read(O / "fusion_protocol.json")["source_hashes"]
    shared_cases = {r["task"]: r for r in S.read(O / "all_predictions_sealed.json")["cases"]
                    if r["endpoint"] == "selected"}
    for entry in S.entries():
        task = entry["task"]
        shared, et, rf, indices = branches(entry, shared_cases[task], prior)
        for endpoint, probability in endpoints(shared, et, rf, task, selection).items():
            assert S.np.isfinite(probability).all() and S.np.allclose(probability.sum(1), 1)
            yield entry, ("global" if endpoint == "global_" else endpoint), probability, indices


def seal():
    selection = select()
    S.save(O / "fusion_selection.json", selection)
    cases = []
    for entry, endpoint, probability, indices in iterate(selection):
        path = O / "private" / f"fusion_{entry['task']}_{endpoint}.npz"
        S.np.savez_compressed(path, probability=probability, prediction=probability.argmax(1), source_rows=indices)
        cases.append(dict(task=entry["task"], endpoint=endpoint, path=str(path), sha256=S.sha(path)))
    assert len(cases) == 115
    S.save(O / "fusion_seal.json", dict(status="all115_before_scoring", cases=cases,
        selection_sha256=S.sha(O / "fusion_selection.json")))


def score_and_audit():
    np = S.np
    selection = S.read(O / "fusion_selection.json")
    seal = S.read(O / "fusion_seal.json")
    assert seal["selection_sha256"] == S.sha(O / "fusion_selection.json")
    assert selection == select()
    cases = {(r["task"], r["endpoint"]): r for r in seal["cases"]}
    truth_path = Path(S.read(O / "protocol.json")["truth_contract"])
    assert S.sha(truth_path) == S.read(S.N / "preparation_freeze.json")["files"][str(truth_path)]
    contract = S.read(truth_path)
    rows = []
    for entry, endpoint, probability, indices in iterate(selection):
        task, k = entry["task"], entry["K"]
        case = cases[task, endpoint]
        assert S.sha(case["path"]) == case["sha256"]
        prediction = probability.argmax(1)
        with np.load(case["path"], allow_pickle=False) as data:
            assert np.array_equal(probability, data["probability"])
            assert np.array_equal(prediction, data["prediction"])
            assert np.array_equal(indices, data["source_rows"])
        target = contract["clinical"] if task == "inhouse" else contract["external"][task]
        assert np.array_equal(indices, target["source_rows"])
        y = np.asarray(target["truth"])
        if task == "inhouse":
            groups = np.asarray(target["group"])
            truth = np.array([np.unique(y[groups == g]).item() for g in np.unique(groups)])
            prediction = np.array([np.bincount(prediction[groups == g], minlength=k).argmax()
                                   for g in np.unique(groups)])
            y = truth
        cm = np.bincount(y*k+prediction, minlength=k*k).reshape(k,k)
        rows.append(dict(task=task, endpoint=endpoint, correct=int(cm.trace()), total=len(y), confusion=cm.tolist()))
    summary = []
    for endpoint in ENDPOINTS:
        external = [r for r in rows if r["endpoint"] == endpoint and r["task"] != "inhouse"]
        clinical = next(r for r in rows if r["endpoint"] == endpoint and r["task"] == "inhouse")
        c, n = sum(r["correct"] for r in external), sum(r["total"] for r in external)
        assert len(external) == 22 and n == 1731 and clinical["total"] == 10
        summary.append(dict(endpoint=endpoint, correct=c, total=n, accuracy=c/n,
                            clinical_correct=clinical["correct"], clinical_total=10))
    S.save(O / "fusion_results.json", dict(status="passed", summary=summary, task_results=rows,
        all115_replayed_from_restored_estimators=True, all_weights_rederived_from_training_oof=True))
