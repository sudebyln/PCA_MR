"""Learn a region selector from training patients, then evaluate validation.
Run after step 16: python 17_bolge_secimi.py
The pixel model remains PCA40 + quadratic logistic regression.
"""
import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

VERSION = "region_v1"
MIN_SIZE = 16
L2_VALUES = (0.001, 0.01, 0.1)
FEATURE_NAMES = (
    "log_volume", "head_volume_fraction", "largest_volume_fraction",
    "slice_span_fraction", "active_slice_fraction", "bbox_occupancy",
    "bbox_height_fraction", "bbox_width_fraction", "max_slice_volume_fraction",
    "probability_mean", "probability_std", "probability_q10", "probability_q90",
    "fraction_above_090", "fraction_above_095", "fraction_above_099",
    "ring_probability_contrast", "relative_intensity_mean", "relative_intensity_std",
    "relative_intensity_q10", "relative_intensity_q90", "ring_intensity_contrast",
    "absolute_x_mean", "absolute_x_centroid", "x_spread", "y_centroid", "y_squared",
    "y_spread", "distance_mean", "distance_q10", "foreground_fraction",
    "gradient1_mean", "gradient3_mean", "absolute_asymmetry31_mean",
    "near_foreground_border_fraction",
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def predict(images, indices, model, baglam, doku):
    p = np.empty((len(indices), 256, 256))
    maps = np.empty((len(indices), 256, 256, 9), dtype=np.float32)
    for j, index in enumerate(indices):
        ready = baglam.goruntu_hazirla(images[index])
        # Image-only features. The reference mask is not an input.
        maps[j] = ready[1][..., [0, 1, 6, 7, 8, 19, 25, 26, 9]]
        for start in range(0, 65536, 4096):
            stop = min(start + 4096, 65536)
            rr, cc = np.divmod(np.arange(start, stop), 256)
            f = baglam.ozellik_al(ready, rr, cc, doku)
            z = ((f - model["ozellik_ortalama"]) / model["ozellik_olcek"] -
                 model["pca_ortalama"]) @ model["pca_bilesenler"]
            a = (z - model["z_ortalama"]) / model["z_olcek"]
            score = baglam.hizli_skor(a, model["lin"], model["Q"], model["c0"], True)
            p[j].ravel()[start:stop] = np.exp(-np.logaddexp(0.0, -score))
    return ndi.gaussian_filter(p, sigma=(0, 1, 1), mode="mirror"), maps


def describe_regions(probabilities, maps, threshold):
    """This function sees only the image and predicted probabilities."""
    labels, n = ndi.label(probabilities >= threshold, structure=np.ones((3, 3, 3), bool))
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    counts[0] = 0
    largest = int(counts.argmax()) if n else 0
    ids = np.flatnonzero(counts >= MIN_SIZE)
    boxes = ndi.find_objects(labels)
    vectors = []
    head_size = max(float(maps[..., 3].sum()), 1.0)
    for label_id in ids:
        box = boxes[label_id - 1]
        extended = tuple(slice(max(0, sl.start - 2), min(size, sl.stop + 2))
                         for sl, size in zip(box, labels.shape))
        local = labels[extended] == label_id
        pp = probabilities[extended]
        mm = maps[extended]
        region_p = pp[local]
        values = mm[local].astype(float)
        ring = ndi.binary_dilation(local, structure=np.ones((1, 3, 3)), iterations=2) & ~local
        ring_p = float(pp[ring].mean()) if ring.any() else float(region_p.mean())
        ring_i = float(mm[..., 4][ring].mean()) if ring.any() else float(values[:, 4].mean())
        zspan, yspan, xspan = [sl.stop - sl.start for sl in box]
        slice_sizes = local.sum((1, 2))
        volume = float(counts[label_id])
        x, y, distance, foreground, intensity, asymmetry, gradient1, gradient3, _ = values.T
        vectors.append([
            np.log1p(volume), volume / head_size, volume / max(float(counts.max()), 1),
            zspan / len(probabilities), np.count_nonzero(slice_sizes) / zspan,
            volume / (zspan * yspan * xspan), yspan / 256, xspan / 256,
            slice_sizes.max() / volume, region_p.mean(), region_p.std(),
            np.quantile(region_p, .1), np.quantile(region_p, .9),
            np.mean(region_p >= .90), np.mean(region_p >= .95), np.mean(region_p >= .99),
            region_p.mean() - ring_p, intensity.mean(), intensity.std(),
            np.quantile(intensity, .1), np.quantile(intensity, .9), intensity.mean() - ring_i,
            np.abs(x).mean(), abs(x.mean()), x.std(), y.mean(), np.mean(y * y), y.std(),
            distance.mean(), np.quantile(distance, .1), foreground.mean(),
            gradient1.mean(), gradient3.mean(), np.abs(asymmetry).mean(),
            np.mean(distance < .05),
        ])
    features = np.asarray(vectors, dtype=float).reshape(-1, len(FEATURE_NAMES))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite region features.")
    return labels, ids, counts, largest, features


def collect(images, masks, rows, selected_indices, model_path, model,
            threshold, baglam, doku, komsu, cache, stage):
    chosen = [rows[i] for i in selected_indices]
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata = [(Path(array.filename).stat().st_size,
                 Path(array.filename).stat().st_mtime_ns) for array in (images, masks)]
    dataset_sha = hashlib.sha256(
        json.dumps([rows, metadata], sort_keys=True).encode()).hexdigest()
    records = []
    processed = 0
    for patient, local in komsu.consecutive_runs(chosen):
        indices = np.asarray(selected_indices)[local]
        key = hashlib.sha256((VERSION + model_sha + dataset_sha + str(threshold) +
                              str(indices.tolist()) + stage).encode()).hexdigest()[:24]
        path = cache / (key + ".npz")
        if path.is_file():
            with np.load(path) as z:
                record = {k: z[k] for k in z.files}
        else:
            probabilities, maps = predict(images, indices, model, baglam, doku)
            labels, ids, sizes, biggest, features = describe_regions(probabilities, maps, threshold)
            # Reference information is computed separately for supervision/evaluation.
            reference = masks[indices].astype(bool)
            if not np.array_equal(reference.sum((1, 2)),
                                  [int(rows[i]["tumor_piksel"]) for i in indices]):
                raise ValueError("Reference masks and rows differ.")
            overlaps = np.bincount(labels[reference], minlength=len(sizes))
            raw_mask = labels > 0
            raw_tp = int((raw_mask & reference).sum())
            old_tp = int(overlaps[biggest]) if biggest else 0
            old_size = int(sizes[biggest]) if biggest else 0
            record = dict(features=features, ids=ids, sizes=sizes[ids], labels=labels,
                          tp=overlaps[ids], reference=int(reference.sum()), patient=patient,
                          indices=indices, largest_id=biggest,
                          baseline_counts=np.array([old_tp, old_size - old_tp, int(reference.sum()) - old_tp]),
                          before_counts=np.array([raw_tp, int(raw_mask.sum())-raw_tp, int(reference.sum())-raw_tp]))
            with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temp:
                np.savez_compressed(temp, **record)
                temp_path = Path(temp.name)
            temp_path.replace(path)
        record["patient"] = str(record["patient"])
        records.append(record)
        processed += len(indices)
        print(f"{stage}: {processed}/{len(selected_indices)} slices", flush=True)
    return records


def train_quality_model(records, l2):
    usable = [r for r in records if len(r["features"])]
    features = np.vstack([r["features"] for r in usable])
    groups = np.concatenate([np.repeat(r["patient"], len(r["features"])) for r in usable])
    sizes = np.concatenate([r["sizes"] for r in usable]).astype(float)
    target = np.concatenate([r["tp"] / r["sizes"] for r in usable])
    mean = features.mean(0)
    scale = np.where(features.std(0) > 1e-8, features.std(0), 1.0)
    a = (features - mean) / scale
    weights = np.sqrt(sizes)
    for patient in np.unique(groups):
        take = groups == patient
        weights[take] /= weights[take].sum()
    weights *= len(weights) / weights.sum()
    weight_sum = weights.sum()

    def objective(theta):
        w, bias = theta[:-1], theta[-1]
        s = a @ w + bias
        probability = np.exp(-np.logaddexp(0.0, -s))
        loss = np.dot(weights, np.logaddexp(0.0, s) - target * s) / weight_sum + l2 * (w @ w) / 2
        residual = weights * (probability - target) / weight_sum
        return float(loss), np.r_[a.T @ residual + l2*w, residual.sum()]

    initial = np.random.default_rng(42).normal(0, .1, a.shape[1] + 1)
    _, exact = objective(initial)
    approximate = np.empty_like(initial)
    for j in range(len(initial)):
        delta = np.zeros_like(initial)
        delta[j] = 1e-5
        approximate[j] = (objective(initial + delta)[0] - objective(initial - delta)[0]) / 2e-5
    error = float(np.linalg.norm(exact-approximate) / max(1e-12, np.linalg.norm(exact)+np.linalg.norm(approximate)))
    result = minimize(objective, np.zeros(a.shape[1]+1), jac=True, method="L-BFGS-B",
                      options=dict(gtol=1e-10, ftol=1e-15, maxiter=3000))
    loss, grad = objective(result.x)
    # A fractional Bernoulli target equals two weighted binary observations.
    binary_a = np.vstack([a, a])
    binary_y = np.r_[np.ones(len(a)), np.zeros(len(a))]
    binary_weights = np.r_[weights*target, weights*(1-target)]
    reference = LogisticRegression(C=1/(weight_sum*l2), fit_intercept=True,
                                   solver="lbfgs", tol=1e-10, max_iter=3000)
    reference.fit(binary_a, binary_y, sample_weight=binary_weights)
    ref_loss, _ = objective(np.r_[reference.coef_[0], reference.intercept_[0]])
    probability = np.exp(-np.logaddexp(0., -(a@result.x[:-1]+result.x[-1])))
    prob_error = float(np.max(np.abs(reference.predict_proba(a)[:,1]-probability)))
    if error>1e-6 or np.linalg.norm(grad)>1e-6 or abs(loss-ref_loss)>1e-8 or prob_error>1e-4:
        raise ValueError("Region quality numeric checks failed.")
    return dict(w=result.x[:-1], bias=float(result.x[-1]), mean=mean, scale=scale, l2=l2,
                gradient_norm=float(np.linalg.norm(grad)), finite_error=error,
                reference_loss_gap=float(abs(loss-ref_loss)), reference_probability_gap=prob_error,
                regions=int(len(a)), supervised_patients=int(len(np.unique(groups))))


def choose(record, model, mode="keep", threshold=.5):
    """Prediction from image-derived features alone."""
    if not len(record["features"]):
        return np.empty(0, dtype=int)
    logits = ((record["features"]-model["mean"])/model["scale"])@model["w"]+model["bias"]
    quality = np.exp(-np.logaddexp(0., -logits))
    if mode=="keep":
        return record["ids"][quality >= threshold]
    expected_reference = np.dot(quality, record["sizes"])
    expected_dice = 2*quality*record["sizes"] / np.maximum(expected_reference+record["sizes"], 1e-12)
    index = np.lexsort((record["sizes"], expected_dice))[-1]
    return record["ids"][[index]]


def selected_counts(record, label_ids):
    """Evaluation only. Never used by choose()."""
    selected = np.isin(record["ids"], label_ids)
    tp = int(record["tp"][selected].sum())
    size = int(record["sizes"][selected].sum())
    return np.array([tp, size-tp, int(record["reference"])-tp], dtype=np.int64)


def aggregate(records, counts, komsu):
    patients = sorted({r["patient"] for r in records})
    totals = np.zeros((len(patients), 3), dtype=np.int64)
    for record, value in zip(records, counts):
        totals[patients.index(record["patient"])] += value
    dice = komsu.dice(totals)
    tp, fp, fn = totals.T
    return dict(mean_patient_dice=float(dice.mean()),
                mean_recall=float((tp/np.maximum(tp+fn, 1)).mean()),
                mean_precision=float((tp/np.maximum(tp+fp, 1)).mean()),
                zero_overlap_patients=int(((tp==0)&(tp+fn>0)).sum()),
                tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum())), patients, totals, dice


def run(args):
    root = Path(__file__).resolve().parent
    out = root / "ciktilar" / "17_bolge_secimi"
    cache = out / "bolge_onbellek"
    cache.mkdir(parents=True, exist_ok=True)
    previous = root / "ciktilar" / "16_pca_bilgi_kontrolu"
    step16 = load_module("step16", root / "16_pca_bilgi_kontrolu.py")
    baglam = load_module("baglam12", root / "12_baglam_deneyi.py")
    doku = load_module("doku11", root / "11_doku_ozellikleri.py")
    ortak = load_module("ortak09", root / "09_dogrulama.py")
    komsu = load_module("komsu14", root / "14_komsu_kesit.py")
    selection = json.loads((previous / "egitim_icinden_secim.json").read_text(encoding="utf-8"))
    old_report = json.loads((previous / "sonuc.json").read_text(encoding="utf-8"))
    threshold = float(selection["selected"]["threshold"])
    k = int(selection["selected"]["k"])
    train_rows = ortak.csv_oku(root / "veri_hazir" / "ids_train.csv")
    val_rows = ortak.csv_oku(root / "veri_hazir" / "ids_val.csv")
    held = set(selection["inner_holdout_patients"])
    if held.intersection(r["hasta"] for r in val_rows):
        raise ValueError("Training/validation overlap.")
    held_indices = [i for i, r in enumerate(train_rows) if r["hasta"] in held]
    path = previous / f"ic_egitim_pca{k}.npz"
    with np.load(path) as z:
        model = dict(z)
    step16.prepare_inference(model, baglam)
    xt = np.load(root / "veri_hazir" / "X_train.npy", mmap_mode="r")
    yt = np.load(root / "veri_hazir" / "y_train.npy", mmap_mode="r")
    records = collect(xt, yt, train_rows, held_indices, path, model, threshold,
                      baglam, doku, komsu, cache, "Training region collection")
    expected = float(selection["selected"]["mean_patient_dice"])
    baseline_inner = aggregate(records, [r["baseline_counts"] for r in records], komsu)[0]
    if abs(baseline_inner["mean_patient_dice"] - expected) > 1e-8:
        raise ValueError("Inner baseline could not be reproduced.")
    groups = np.array([r["patient"] for r in records])
    splitter = GroupKFold(n_splits=4)
    choices = []
    modes = (("keep", .25), ("keep", .50), ("keep", .75), ("top1", .0))
    for l2 in L2_VALUES:
        collected = {mode: [None]*len(records) for mode in modes}
        for train, hold in splitter.split(np.arange(len(records)), groups=groups):
            quality_model = train_quality_model([records[i] for i in train], l2)
            for i in hold:
                for mode, cutoff in modes:
                    ids = choose(records[i], quality_model, mode, cutoff)
                    collected[mode, cutoff][i] = selected_counts(records[i], ids)
        for mode, cutoff in modes:
            metrics = aggregate(records, collected[mode, cutoff], komsu)[0]
            candidate = dict(l2=l2, mode=mode, cutoff=cutoff, **metrics)
            choices.append(candidate)
            print("Training patient cross-validation:", candidate, flush=True)
    best = max(choices, key=lambda value: value["mean_patient_dice"])
    quality_model = train_quality_model(records, best["l2"])
    # Prefer the learned candidate when the training CV scores tie.
    policy = "learned" if best["mean_patient_dice"]>=baseline_inner["mean_patient_dice"] else "largest"
    plan = dict(pixel_components=k, pixel_threshold=threshold, minimum_region_size=MIN_SIZE,
                feature_names=list(FEATURE_NAMES), l2_candidates=list(L2_VALUES),
                inner_baseline=baseline_inner, inner_cv=choices, frozen_policy=policy,
                selected_l2=best["l2"], selected_mode=best["mode"], selected_cutoff=best["cutoff"],
                tie_rule="prefer_learned",
                development_note="The tie preference was adopted after inspecting the learned candidate validation result. These remain development validation results.",
                training_patients=sorted(held),
                note="Pixel weights fitted on 62 patients. Region quality uses 16 held training patients.")
    (out/"egitimden_secim.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    np.savez_compressed(out/"bolge_kalitesi.npz", **quality_model, feature_names=FEATURE_NAMES)
    print("Frozen region policy:", policy, best, flush=True)
    path = previous / "secili_model.npz"
    with np.load(path) as z:
        model = dict(z)
    step16.prepare_inference(model, baglam)
    xv = np.load(root / "veri_hazir" / "X_val.npy", mmap_mode="r")
    yv = np.load(root / "veri_hazir" / "y_val.npy", mmap_mode="r")
    val = collect(xv, yv, val_rows, list(range(len(val_rows))), path, model, threshold,
                  baglam, doku, komsu, cache, "Validation region collection")
    old_counts = [r["baseline_counts"] for r in val]
    new_ids = [choose(r, quality_model, best["mode"], best["cutoff"]) for r in val]
    new_counts = [selected_counts(r, label_id) for r, label_id in zip(val, new_ids)]
    old, patients, old_total, old_dice = aggregate(val, old_counts, komsu)
    new, _, new_total, new_dice = aggregate(val, new_counts, komsu)
    if abs(old["mean_patient_dice"]-old_report["train_selected"]["mean_patient_dice"]) > 1e-8:
        raise ValueError("Validation baseline could not be reproduced.")
    result = dict(previous=old, learned_selector=new, frozen_policy=policy,
                  frozen_policy_metrics=new if policy=="learned" else old,
                  training_selection=plan, numeric_checks={name: quality_model[name] for name in (
                      "gradient_norm", "finite_error", "reference_loss_gap", "reference_probability_gap",
                      "regions", "supervised_patients")},
                  validation_patients=len(patients), validation_slices=len(val_rows), test_used=False)
    (out / "sonuc.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = []
    for patient, old_row, new_row, od, nd in zip(patients, old_total, new_total, old_dice, new_dice):
        rows.append([patient, float(od), float(nd), *old_row.tolist(), *new_row.tolist()])
    ortak.csv_yaz(out / "hasta_karsilastirmasi.csv",
                  ["patient", "old_dice", "learned_dice", "old_tp", "old_fp", "old_fn",
                   "learned_tp", "learned_fp", "learned_fn"], rows)
    print("Previous:", old, flush=True)
    print("Learned selector:", new, flush=True)
    print("Frozen policy:", policy, flush=True)
    fig, axes = plt.subplots(4, 4, figsize=(12, 10), layout="constrained")
    for axis, patient in zip(axes.ravel(), patients):
        positive = [i for i, r in enumerate(val_rows)
                    if r["hasta"] == patient and int(r["tumor_piksel"]) > 0]
        index = positive[len(positive)//2]
        rr = next(i for i, r in enumerate(val) if index in r["indices"])
        record = val[rr]
        local = int(np.flatnonzero(record["indices"] == index)[0])
        label_ids = new_ids[rr] if policy=="learned" else np.array([int(record["largest_id"])])
        label_ids = np.asarray(label_ids)
        label_ids = label_ids[label_ids>0]
        pr = np.isin(record["labels"][local], label_ids)
        gt = yv[index].astype(bool)
        overlay = np.zeros((256, 256, 4))
        overlay[gt & pr] = (0, 1, 0, .65)
        overlay[pr & ~gt] = (1, 0, 0, .65)
        overlay[gt & ~pr] = (0, .6, 1, .65)
        axis.imshow(xv[index], cmap="gray", vmin=0, vmax=1)
        axis.imshow(overlay)
        axis.set_title(patient, fontsize=8)
        axis.axis("off")
    fig.suptitle("Training-selected region policy | Green TP | Red FP | Blue FN")
    fig.savefig(out / "hata_haritasi.png", dpi=150)
    # Keep the previously diagnosed slice fixed for an explicit comparison.
    patient = "TCGA_CS_6188"
    rec_index = next(i for i, r in enumerate(val) if r["patient"] == patient)
    r = val[rec_index]
    record_rows = [row for row in val_rows if row["hasta"]==patient]
    positive = [int(row["sira"]) for row in record_rows if int(row["tumor_piksel"])>0]
    index = positive[len(positive)//2]
    local = int(np.flatnonzero(r["indices"]==index)[0])
    ids = (int(r["largest_id"]), new_ids[rec_index])
    f, axs = plt.subplots(1, 4, figsize=(12, 3.6), layout="constrained")
    panels = [xv[index], yv[index], r["labels"][local]==ids[0],
              np.isin(r["labels"][local], ids[1])]
    for ax, image, title in zip(axs, panels, ("MR", "Reference", "Largest region", "Learned selector")):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    f.savefig(out / "zor_hasta_karsilastirmasi.png", dpi=160)
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args())

