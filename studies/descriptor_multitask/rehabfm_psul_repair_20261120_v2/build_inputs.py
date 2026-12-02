"""Rebuild PSUL inputs while keeping the fixed record ledger and the original class axes."""
import os
import re
import sys
from collections import defaultdict
from math import gcd
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
O = Path(__file__).resolve().parent
sys.path.insert(0, str(O))
import study as S
from scipy.io import loadmat
from scipy.signal import resample_poly
from rehabfm.config import CONTEXT_WINDOWS, MODALITIES
from rehabfm.data import tokenize

sys.path.insert(0, str(S.N))
from fixed_interfaces import canonical_describe

RAW = Path(os.environ["REHABFM_PSUL_ROOT"])
OLD = Path(os.environ["REHABFM_PSUL_CACHE"])
MODALITY_FIELDS = (("EMG", "EMG", "EmgFreq"), ("Angles", "SKEL", "KinFreq"))


def unordered_recordings(structure):
    """Discover arrays by signal fields, independent of upper-limb field names."""
    recordings = []
    for value in vars(structure).values():
        trials = list(S.np.atleast_1d(value).flat)
        if trials and all(any(S.np.ndim(getattr(trial, key, None)) == 2
                              for key, _, _ in MODALITY_FIELDS) for trial in trials):
            recordings.append(trials)
    assert recordings
    return recordings


def limb_tokens(recordings, rates, replacement_counts=None):
    result = []
    for trials in recordings:
        signals = {}
        for field, modality, rate_field in MODALITY_FIELDS:
            source_rate = rates[rate_field]
            dest_rate = MODALITIES[modality]["canonical_fs"]
            divisor = gcd(source_rate, dest_rate)
            parts = []
            for trial in trials:
                matrix = getattr(trial, field, None)
                if S.np.ndim(matrix) == 2:
                    values = matrix.astype(S.np.float32)
                    if replacement_counts is not None:
                        replacement_counts[modality] += int((~S.np.isfinite(values)).sum())
                    values = S.np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
                    parts.append(resample_poly(values, dest_rate // divisor,
                                               source_rate // divisor, axis=-1).astype(S.np.float32))
            if parts:
                signals[modality] = S.np.concatenate(parts, axis=-1)
        assert len(signals) == len(MODALITY_FIELDS)
        span = min(value.shape[-1] / MODALITIES[modality]["canonical_fs"]
                   for modality, value in signals.items())
        tokens, _, _ = tokenize({modality: value[:, :int(span * MODALITIES[modality]["canonical_fs"])]
                                 for modality, value in signals.items()})
        result.append({key: S.np.asarray(value, dtype=S.np.float32) for key, value in tokens.items()})
    return result


def window_descriptors(limbs, start, describe):
    blocks = []
    for modality in sorted(item[1] for item in MODALITY_FIELDS):
        vectors = []
        for limb in limbs:
            windows = limb[modality][start:start + CONTEXT_WINDOWS]
            if not len(windows) or not S.np.any(windows != 0):
                continue
            vectors.append(describe(windows, modality))
        assert vectors, "An original record interval has no usable signal"
        assert len({len(vector) for vector in vectors}) == 1
        blocks.append(S.np.mean(vectors, axis=0, dtype=S.np.float64).astype(S.np.float32))
    return S.np.concatenate(blocks)


def rebuild():
    assert not (O / "data_manifest.json").exists()
    S.torch.set_num_threads(2)
    old_manifest = S.read(S.N / "data_manifest.json")
    entry = next(row for row in old_manifest["entries"] if row["task"] == "psul")
    archive = Path(entry["original_descriptor_source"])
    assert S.sha(archive) == entry["original_descriptor_sha256"]
    original = S.torch.load(archive, map_location="cpu", weights_only=False)
    old_x = S.np.asarray(original["spatial"], dtype=S.np.float32)
    groups = S.np.asarray(original["corrected_sub"])
    describe = canonical_describe()
    new_x = S.np.empty_like(old_x)
    assigned = S.np.zeros(len(old_x), dtype=bool)
    sources = {}
    limb_counts = defaultdict(int)
    nonfinite_sample_counts = defaultdict(int)
    only_one_limb_intervals = 0
    files = sorted(RAW.glob("*/*.mat"))
    for path in files:
        match = re.fullmatch(r"(ST|HS)(\d+)", path.stem)
        if not match:
            continue
        # The filename is used solely to join an existing record ledger entry.
        ledger_group = 26000 + int(match[2]) + (500 if match[1] == "HS" else 0)
        rows = S.np.flatnonzero(groups == ledger_group)
        assert len(rows) and not assigned[rows].any()
        cache = OLD / (path.stem + ".pt")
        cached = S.torch.load(cache, weights_only=False, map_location="cpu")["tokens"]
        total = min(len(t) for t in cached.values())
        starts = list(range(0, max(1, total - CONTEXT_WINDOWS + 1), CONTEXT_WINDOWS))
        assert len(starts) == len(rows)
        for row, start in zip(rows, starts):
            expected = S.np.concatenate([describe(S.np.asarray(cached[key])[start:start + CONTEXT_WINDOWS], key)
                                          for key in sorted(cached)])
            assert S.np.array_equal(old_x[row], expected), "Legacy row lineage differs"
        sources[str(path)] = S.sha(path)
        sources[str(cache)] = S.sha(cache)
        raw = loadmat(path, squeeze_me=True, struct_as_record=False)["s"]
        rates = {rate: int(getattr(raw, rate)) for _, _, rate in MODALITY_FIELDS}
        recordings = unordered_recordings(raw)
        limbs = limb_tokens(recordings, rates, nonfinite_sample_counts)
        # Rename and reverse every container key to test that neither group field names nor limb order select a signal.
        synthetic = type("RenamedRecordings", (), {})()
        for i, limb in enumerate(reversed(recordings)):
            setattr(synthetic, f"opaque_{i}", limb)
        renamed = limb_tokens(unordered_recordings(synthetic), rates)
        for row, start in zip(rows, starts):
            vector = window_descriptors(limbs, start, describe)
            assert S.np.array_equal(vector, window_descriptors(renamed, start, describe))
            assert vector.shape == old_x[row].shape
            new_x[row] = vector
            only_one_limb_intervals += int(len(limbs) > 1 and
                sum(all(len(values) > start for values in limb.values()) for limb in limbs) == 1)
        limb_counts[len(limbs)] += 1
        assigned[rows] = True
    assert assigned.all() and S.np.isfinite(new_x).all()
    assert S.np.any(new_x != old_x)

    for path_field in ["training_path", "query_path"]:
        key = path_field.replace("_path", "_sha256")
        assert S.sha(entry[path_field]) == entry[key]
        sources[entry[path_field]] = entry[key]
    with S.np.load(entry["training_path"], allow_pickle=False) as data:
        x, labels, train_groups = data["x"], data["y"], data["group"]
    training_mask = S.np.asarray(original["cmtr"])
    match_by_group = defaultdict(list)
    for i in S.np.flatnonzero(training_mask):
        match_by_group[int(groups[i]), old_x[i].tobytes()].append(i)
    fit_rows = [match_by_group[int(group), value.tobytes()].pop(0) for group, value in zip(train_groups, x)]
    with S.np.load(entry["query_path"], allow_pickle=False) as data:
        indices = data["source_rows"]
        assert S.np.array_equal(old_x[indices], data["x"])
        assert S.np.array_equal(indices, S.np.flatnonzero(S.np.asarray(original["cmte"])))
    assert not set(train_groups) & set(groups[indices])
    assert len(fit_rows) == 78 and len(indices) == 27 and len(old_x) == 105
    folder = O / "inputs_private"
    folder.mkdir(exist_ok=False)
    train_path, query_path = folder / "psul_train.npz", folder / "psul_query.npz"
    S.np.savez_compressed(train_path, x=new_x[fit_rows], y=labels, group=train_groups)
    S.np.savez_compressed(query_path, x=new_x[indices], source_rows=indices)
    entry.update(training_path=str(train_path), query_path=str(query_path),
                 training_sha256=S.sha(train_path), query_sha256=S.sha(query_path))
    S.save(O / "data_manifest.json", old_manifest)
    S.save(folder / "source_bindings.json", sources)
    S.save(O / "repair_receipt.json", dict(status="passed", source_files=sum(limb_counts.values()),
        matched_legacy_train_and_test_rows=105, training_records=78, test_records=27,
        changed_train_records=int(S.np.any(new_x[fit_rows] != old_x[fit_rows], axis=1).sum()),
        changed_test_records=int(S.np.any(new_x[indices] != old_x[indices], axis=1).sum()),
        available_limbs_distribution=limb_counts, multi_limb_records_with_one_limb_in_interval=only_one_limb_intervals,
        nonfinite_raw_sensor_samples_zero_filled_by_modality=nonfinite_sample_counts,
        actual_feature_recipe="Equal mean of per-limb descriptors of all supplied signals in the frozen 60-second record interval",
        opaque_field_rename_and_order_reversal_exact_for_all105=True, preserved_train_labels_groups_and_fixed_row_order=True,
        original_disease_labels_not_used_to_select_input=True, truth_contract_loaded=False,
        source_binding_sha256=S.sha(folder / "source_bindings.json")))


if __name__ == "__main__":
    rebuild()
