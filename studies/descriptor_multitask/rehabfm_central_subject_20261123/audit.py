"""Recount sealed width experiment results with a separate scoring implementation."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import central_width as C
import study as S
import numpy as np


def recount(target, values, task):
    y = target["truth"]
    if task!="inhouse":
        return y,values
    groups = target["group"]
    labels = {}
    votes = defaultdict(Counter)
    for group,label,prediction in zip(groups,y,values,strict=True):
        assert labels.setdefault(group,label)==label
        votes[group][prediction] += 1
    order = sorted(votes)
    return [labels[g] for g in order],[min(votes[g],key=lambda k:(-votes[g][k],k)) for g in order]


def verify_gate(truth):
    assert (HERE/"gate_completion.txt").read_text().strip().endswith("\t0")
    seal = S.read(HERE/"gate_seal.json")
    report = S.read(HERE/"gate_results.json")
    chosen = S.read(HERE/"gate_selection.json")
    assert S.sha(HERE/"gate_selection.json")==seal["config_sha256"]
    assert S.sha(HERE/"gate_seal.json")==report["prediction_seal_sha256"]
    assert S.sha(HERE/"gate_protocol.json")==chosen["protocol_sha256"]
    assert S.sha(HERE/"gate.py")==chosen["script_sha256"]
    aggregate = {r["task"]:r for r in report["task_results"]}
    assert len(aggregate)==len(seal["cases"])==23
    outputs = Counter()
    for row in seal["cases"]:
        task = row["task"]
        target = truth["clinical"] if task=="inhouse" else truth["external"][task]
        assert S.sha(row["path"])==row["sha256"]
        with np.load(row["path"],allow_pickle=False) as a:
            assert a["rows"].tolist()==target["source_rows"]
            pred,ablated,base,alpha,disagree = (a[k].tolist() for k in
                ("prediction","ablated","base","alpha","disagreement"))
        reference = aggregate[task]
        assert np.isclose(sum(alpha),reference["record_weight_sum"]) and len(alpha)==reference["record_count"]
        assert sum(disagree)==reference["disagreements"]
        assert sum(a!=b for a,b in zip(pred,base,strict=True))==reference["decisions_changed_from_statistical"]
        y,p = recount(target,pred,task)
        _,i = recount(target,ablated,task)
        _,b = recount(target,base,task)
        flags = [a==r for a,r in zip(y,p,strict=True)]
        before = [a==r for a,r in zip(y,b,strict=True)]
        assert sum(flags)==reference["correct"] and len(y)==reference["total"]
        assert sum(before)==reference["statistical_correct"]
        assert sum(a==r for a,r in zip(y,i,strict=True))==reference["without_encoder_correct"]
        assert sum(a and not r for a,r in zip(flags,before,strict=True))==reference["corrected"]
        assert sum(r and not a for a,r in zip(flags,before,strict=True))==reference["newly_wrong"]
        if task!="inhouse":
            outputs.update({k:reference[k] for k in report["external"]})
    for key,value in report["external"].items():
        assert np.isclose(value,outputs[key])
    mean = outputs["record_weight_sum"]/outputs["record_count"]
    success = outputs["correct"]>=1385 and mean>=.60 and outputs["correct"]>max(
        outputs["without_encoder_correct"],outputs["statistical_correct"])
    assert report["passed_target"]==success
    return dict(predictions_recounted=23,observed_mean_weight=mean,passed_target=success,
                external_correct=outputs["correct"],without_encoder_correct=outputs["without_encoder_correct"])


def verify_overall(truth):
    assert (HERE/"overall_completed").exists()
    results = {r["task"]:r for r in csv.DictReader((HERE/"Overall_By_Task.csv").open())}
    seal = S.read(HERE/"overall_seal.json")
    receipt = S.read(HERE/"overall_receipt.json")
    selection = S.read(HERE/"overall_selection.json")
    assert S.sha(HERE/"Overall_By_Task.csv")==receipt["task_summary_sha256"]
    assert S.sha(HERE/"overall_selection.json")==seal["selection_sha256"]
    assert S.sha(HERE/"overall_protocol.json")==selection["protocol_sha256"]
    assert len(seal["cases"])==len(results)==23
    weights = {r["task"]:r["alpha"] for r in selection["choices"]}
    ext_count = ext_score = identity_score = 0
    weight_sum = 0.
    for case in seal["cases"]:
        task = case["task"]
        target = truth["clinical"] if task=="inhouse" else truth["external"][task]
        assert S.sha(case["path"])==case["sha256"]
        with np.load(case["path"],allow_pickle=False) as ar:
            p = ar["pred"].tolist()
            identity = ar["identity"].tolist()
            assert ar["rows"].tolist()==target["source_rows"]
        y,p = recount(target,p,task)
        _,identity = recount(target,identity,task)
        correct = sum(a==b for a,b in zip(y,p,strict=True))
        id_correct = sum(a==b for a,b in zip(y,identity,strict=True))
        row = results[task]
        assert (float(row["central_weight"]),int(row["correct"]),int(row["total"]))==(weights[task],correct,len(y))
        assert int(row["without_encoder_correct"])==id_correct
        if task!="inhouse":
            ext_count += len(y)
            ext_score += correct
            identity_score += id_correct
            weight_sum += weights[task]*len(y)
        else:
            assert correct==receipt["internal_correct"]
    assert ext_count==receipt["external_total"]==1731 and ext_score==receipt["external_correct"]
    assert identity_score==receipt["external_without_encoder_correct"]
    assert np.isclose(weight_sum/ext_count,receipt["external_record_weighted_central_weight"])
    assert weight_sum/ext_count>=.60
    return dict(predictions_recounted=23, external_correct=ext_score, without_encoder_correct=identity_score,
                weighted_central_weight=weight_sum/ext_count,
                tasks_at_zero=sum(alpha==0 for alpha in weights.values()),
                summary_sha256=S.sha(HERE/"Overall_By_Task.csv"))


def main():
    assert (HERE/"completion.txt").read_text().strip().endswith("\t0")
    C.check()
    select = S.read(HERE/"selection.json")
    seal = S.read(HERE/"prediction_seal.json")
    assert seal["selection_sha256"] == S.sha(HERE/"selection.json")
    truth_path = Path(S.read(C.PARENT/"protocol.json")["truth_contract"])
    assert S.sha(truth_path) == S.read(S.N/"preparation_freeze.json")["files"][str(truth_path)]
    truth = S.read(truth_path)
    records = {(r["variant"],r["task"],r["arm"]): (int(r["correct"]),int(r["total"]))
               for r in csv.DictReader((HERE/"Width_By_Task.csv").open())}
    assert len(records)==len(seal["cases"])==69 and len({r["path"] for r in seal["cases"]})==69
    base_seal = S.read(C.PARENT/"fusion_seal.json")
    controls = {r["task"]:r for r in base_seal["cases"] if r["endpoint"]=="native_ET"}
    paired = defaultdict(lambda:[0,0])
    params = {}
    fold_budget_by_task = {}
    for width in C.WIDTHS:
        for fold in (*C.FOLDS,"full"):
            folder = C.PRIVATE/f"{width}_{fold}"
            r = S.read(folder/"training.json")
            assert r["status"]=="passed" and S.sha(folder/"model.pt")==r["sha256"]
            assert len(r["tasks"])==23 and sum(r["tasks"].values())==C.BLOCKS*C.STEPS and min(r["tasks"].values())>0
            if fold in fold_budget_by_task:
                assert fold_budget_by_task[fold]==r["tasks"]
            fold_budget_by_task[fold] = r["tasks"]
            params[width] = r["parameters"]
    for r in seal["cases"]:
        task = r["task"]
        source = truth["clinical"] if task=="inhouse" else truth["external"][task]
        assert S.sha(r["path"])==r["sha256"]
        with np.load(r["path"],allow_pickle=False) as ar:
            assert ar["source_rows"].tolist()==source["source_rows"]
            p = ar["pred"].tolist()
        y = source["truth"]
        if task=="inhouse":
            votes = defaultdict(Counter)
            labels = {}
            for group,label,value in zip(source["group"],y,p,strict=True):
                assert labels.setdefault(group,label)==label
                votes[group][value] += 1
            p = [min(votes[group],key=lambda value:(-votes[group][value],value)) for group in sorted(votes)]
            y = [labels[group] for group in sorted(votes)]
        else:
            control = controls[task]
            assert S.sha(control["path"])==control["sha256"]
            with np.load(control["path"],allow_pickle=False) as ar:
                assert ar["source_rows"].tolist()==source["source_rows"]
                old = ar["prediction"].tolist()
            gains = paired[r["variant"],r["arm"]]
            for actual,before,after in zip(y,old,p,strict=True):
                gains[0] += before!=actual and after==actual
                gains[1] += before==actual and after!=actual
        assert (sum(a==b for a,b in zip(y,p,strict=True)),len(y))==records[r["variant"],task,r["arm"]]
    widths = {}
    for row in csv.DictReader((HERE/"Width_Summary.csv").open()):
        width,arm = row["variant"],row["arm"]
        chosen = select["variants"][width]
        counts = (Counter(float(r["alpha"]) for r in chosen) if arm=="central60"
                  else ({1.:23} if arm=="central100" else {0.:23}))
        assert arm=="matched_without_encoder" or min(counts)>=.60
        external = [value for (w,t,a),value in records.items() if w==width and a==arm and t!="inhouse"]
        assert sum(r[0] for r in external)==int(row["external_correct"])
        assert sum(r[1] for r in external)==int(row["external_total"])==1731
        assert records[width,"inhouse",arm]==(int(row["internal_correct"]),10)
        corrected,lost = paired[width,arm]
        assert 1371+corrected-lost==int(row["external_correct"])
        widths[f"{width}/{arm}"] = dict(central_weight_counts=dict(counts),
                                      correct=int(row["external_correct"]), total=1731,
                                      corrected_vs_statistical=corrected, newly_wrong_vs_statistical=lost,
                                      target_80_met=arm!="matched_without_encoder" and int(row["external_correct"])>=1385)
    S.save(HERE/"independent_audit.json",dict(status="passed",prediction_sets_recounted=69,
           independent_patient_vote=True, all_23_update_all_variants=True,
           equal_task_update_counts_within_fold=True, model_parameters=params,
           selected_before_fixed=select["selected_variant"], widths=widths,
           overall=verify_overall(truth),gate=verify_gate(truth),
           width_summary_sha256=S.sha(HERE/"Width_Summary.csv"),
           width_by_task_sha256=S.sha(HERE/"Width_By_Task.csv")))


if __name__=="__main__":
    main()
