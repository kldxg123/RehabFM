"""Rebuild public GaitPDB descriptors and evaluate an independent patient-code split."""
import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from descriptor import describe


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evaluate(truth, predicted):
    return dict(n=len(truth), correct=int(np.sum(truth == predicted)),
                accuracy=float(np.mean(truth == predicted)),
                balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
                macro_F1=float(f1_score(truth, predicted, average="macro")),
                confusion_true_by_predicted=confusion_matrix(truth, predicted, labels=[0, 1]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pattern = re.compile(r"((?:Ga|Ju|Si)(Co|Pt)\d+)_\d+\.txt")
    checksums = (args.raw / "SHA256SUMS.txt").read_bytes()
    manifest = {name: value for value, name in
                (line.split() for line in checksums.decode().splitlines() if line.strip())}
    names = sorted(name for name in manifest if pattern.fullmatch(name))
    if len(names) != 306:
        raise ValueError("Expected 306 registered force recordings for version 1.0.0")
    subjects, labels, features = [], [], []
    seen = {}
    ambiguous_subjects = set()
    short = duplicates = 0
    for name in names:
        path = args.raw / name
        if digest(path.read_bytes()) != manifest[name]:
            raise ValueError(f"Digest mismatch for {name}")
        subject, cls = pattern.fullmatch(name).groups()
        force = np.loadtxt(path, dtype=np.float32, usecols=(17, 18), ndmin=2).T
        force = np.nan_to_num(force, nan=0.0, posinf=0.0, neginf=0.0)
        windows = force.shape[1] // 500
        if windows < 12:
            short += 1
            continue
        force = force[:, :windows * 500]
        norm = (force - force.mean(-1, keepdims=True)) / (force.std(-1, keepdims=True) + 1e-6)
        vec = describe(norm.reshape(2, windows, 500).transpose(1, 0, 2)[:12])
        key = digest(vec.tobytes())
        if key in seen:
            if seen[key] != (subject, cls):
                ambiguous_subjects.update((subject, seen[key][0]))
            duplicates += 1
            continue
        seen[key] = (subject, cls)
        subjects.append(subject)
        labels.append(int(cls == "Pt"))
        features.append(vec)
    X, y, group = np.stack(features), np.array(labels), np.array(subjects)
    keep = ~np.isin(group, list(ambiguous_subjects))
    excluded_unique_rows = int(np.sum(~keep))
    X, y, group = X[keep], y[keep], group[keep]
    unique, indices = np.unique(group, return_index=True)
    train, test = train_test_split(unique, stratify=y[indices], test_size=.25, random_state=20261202)
    a, b = np.isin(group, train), np.isin(group, test)
    assert not (set(group[a]) & set(group[b]))
    assert X.shape[1] == 341 and np.isfinite(X).all()
    model = ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=1).fit(X[a], y[a])
    prediction = model.predict(X[b])
    patients = np.unique(group[b])
    patient_y = np.array([y[group == s][0] for s in patients])
    # Resolve an exact tie to class zero.
    votes = np.array([np.mean(prediction[group[b] == s]) > .5 for s in patients], dtype=int)
    report = dict(protocol="Independent GaitPDB raw-data demonstration v1", data_version="1.0.0",
                  manifest_sha256=digest(checksums), file_checks=len(names), excluded_short=short,
                  duplicate_descriptor_rows_removed=duplicates, feature_columns=X.shape[1],
                  all_codes_in_cross_code_exact_duplicates_excluded=len(ambiguous_subjects),
                  unique_descriptor_rows_excluded_for_ambiguous_codes=excluded_unique_rows,
                  train_records=int(a.sum()), test_records=int(b.sum()), train_groups=len(train),
                  test_groups=len(test), train_groups_control_PD=np.bincount(y[indices][np.isin(unique, train)]).tolist(),
                  test_groups_control_PD=np.bincount(patient_y).tolist(), group_overlap=0,
                  split_seed=20261202, splitter="stratified holdout of full filename subject prefix",
                  readout="ExtraTrees, 300 trees, seed 0, all other sklearn defaults",
                  recording=evaluate(y[b], prediction), subject_majority=evaluate(patient_y, votes),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
