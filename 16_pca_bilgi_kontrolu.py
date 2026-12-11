"""Train-only patient holdout for PCA20 vs PCA40 quadratic logistic models.
Run: python 16_pca_bilgi_kontrolu.py
Requires completed steps 12 and 14. Uses existing 1:3 patch centers.
The PCA, scalers and model are fitted afresh inside the training holdout.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

COMPONENTS = (20, 40)
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
L2 = 0.001


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fit_model(features, labels, k, baglam, training):
    mean = features.mean(0)
    scale = np.where(features.std(0) > 1e-8, features.std(0), 1.0)
    scaled = (features - mean) / scale
    center = scaled.mean(0)
    values, vectors = np.linalg.eigh(np.cov(scaled, rowvar=False))
    vectors = vectors[:, np.argsort(values)[::-1][:k]]
    z = (scaled - center) @ vectors
    zmean = z.mean(0)
    zscale = np.where(z.std(0) > 1e-8, z.std(0), 1.0)
    a = (z - zmean) / zscale
    phi = baglam.phi_uret(a, True)
    pmean = phi.mean(0)
    pscale = np.where(phi.std(0) > 1e-8, phi.std(0), 1.0)
    B = np.ascontiguousarray((phi - pmean) / pscale)
    finite_error = training.gradyan_kontrol(B, labels, L2)

    def objective(theta):
        loss, dw, db = training.kayip_gradyan(B, labels, theta[:-1], theta[-1], L2)
        return loss, np.r_[dw, db]

    result = minimize(objective, np.zeros(B.shape[1] + 1), method="L-BFGS-B",
                      jac=True, options=dict(maxiter=3000, gtol=1e-9, ftol=1e-15, maxls=40))
    loss, grad = objective(result.x)
    norm = float(np.linalg.norm(grad))
    reference = training.referans_kontrol(B, labels, result.x[:-1], result.x[-1], L2)
    if not reference["kontrol_gecti"] or norm >= 1e-6:
        raise ValueError(f"Numeric checks failed for PCA{k}: {norm}, {reference}")
    model = dict(w=result.x[:-1], b=float(result.x[-1]),
                 ozellik_ortalama=mean, ozellik_olcek=scale,
                 pca_ortalama=center, pca_bilesenler=vectors,
                 z_ortalama=zmean, z_olcek=zscale, phi_ortalama=pmean,
                 phi_olcek=pscale, karesel=True, bilesen_sayisi=k,
                 ozellik_surumu="context_v1", kontroller_gecti=True, l2=L2)
    checks = dict(k=k, loss=loss, gradient_norm=norm, steps=int(result.nit),
                  solver_status=str(result.message), finite_gradient_error=finite_error,
                  reference=reference, training_samples=len(labels))
    print(f"PCA{k}: {B.shape[1]} LR inputs, loss={loss:.6f}, gradient={norm:.3g}; checks passed.", flush=True)
    return model, checks


def prepare_inference(model, baglam):
    model["lin"], model["Q"], model["c0"] = baglam.hizli_skor_parametreleri(
        model["w"], float(model["b"]), model["phi_ortalama"], model["phi_olcek"],
        True, d=int(model["bilesen_sayisi"]))


def largest(mask):
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    if not n:
        return np.zeros_like(mask)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == counts.argmax()


def evaluate(images, masks, rows, global_indices, models, thresholds,
             baglam, doku, ortak, komsu, step13, label):
    chosen_rows = [rows[i] for i in global_indices]
    patients, pids = np.unique([r["hasta"] for r in chosen_rows], return_inverse=True)
    cases = [(mi, t) for mi in range(len(models)) for t in thresholds]
    totals = np.zeros((len(cases), len(patients), 3), dtype=np.int64)
    per_slice = np.zeros((len(cases), len(chosen_rows), 3), dtype=np.int64)
    processed = 0
    previews = {}
    # Every patient's fixed middle positive slice is selected before inference.
    demo = {}
    for patient in patients:
        positives = [i for i, r in enumerate(chosen_rows)
                     if r["hasta"] == patient and int(r["tumor_piksel"]) > 0]
        if positives:
            demo[patient] = positives[len(positives) // 2]
    for patient, local_indices in komsu.consecutive_runs(chosen_rows):
        indices = np.asarray(global_indices)[local_indices]
        reference = masks[indices].astype(bool)
        expected = np.array([int(chosen_rows[i]["tumor_piksel"]) for i in local_indices])
        if not np.array_equal(reference.sum((1, 2)), expected):
            raise ValueError("Mask and index rows differ.")
        probabilities = np.stack([
            np.stack([step13.tahmin_et(images[i], model, baglam, doku) for i in indices])
            for model in models])
        smooth = np.stack([ndi.gaussian_filter(p, sigma=(0, 1, 1), mode="mirror")
                           for p in probabilities])
        for ci, (mi, threshold) in enumerate(cases):
            prediction = largest(smooth[mi] >= threshold)
            values = komsu.pixel_counts(prediction, reference)
            per_slice[ci, local_indices] = values
            np.add.at(totals[ci], pids[local_indices], values)
            location = np.flatnonzero(local_indices == demo.get(patient, -1))
            if location.size:
                previews[ci, patient] = (int(indices[location.item()]),
                                         prediction[location.item()].copy())
        processed += len(indices)
        print(f"{label}: {processed}/{len(global_indices)} slices", flush=True)
    dice = komsu.dice(totals)
    records = []
    for ci, (mi, threshold) in enumerate(cases):
        tp, fp, fn = totals[ci].T
        records.append(dict(k=int(models[mi]["bilesen_sayisi"]), threshold=threshold,
                            mean_patient_dice=float(dice[ci].mean()),
                            mean_recall=float((tp / np.maximum(tp + fn, 1)).mean()),
                            mean_precision=float((tp / np.maximum(tp + fp, 1)).mean()),
                            zero_overlap_patients=int((tp == 0).sum()),
                            tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum())))
    return records, totals, patients, previews


def run(args):
    root = Path(__file__).resolve().parent
    out = root / "ciktilar" / "16_pca_bilgi_kontrolu"
    out.mkdir(parents=True, exist_ok=True)
    baglam = module("baglam12", root / "12_baglam_deneyi.py")
    training = module("training10", root / "10_ayar_taramasi.py")
    ortak = module("ortak09", root / "09_dogrulama.py")
    doku = module("doku11", root / "11_doku_ozellikleri.py")
    komsu = module("komsu14", root / "14_komsu_kesit.py")
    step13 = module("step13", root / "13_son_islem.py")
    data = root / "veri_hazir"
    source = root / "ciktilar" / "egitim_yamalari_1_3.npz"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as z:
        y = z["y"].astype(float)
        coords = z["konumlar"].astype(int)
    with np.load(root / "ciktilar" / "12_baglam_deneyi" / "egitim_baglam_1_3.npz") as z:
        if str(z["egitim_sha256"]) != source_hash or str(z["ozellik_surumu"]) != "context_v1":
            raise ValueError("Feature cache identity differs.")
        features = z["F"].astype(float)
    train_rows = ortak.csv_oku(data / "ids_train.csv")
    val_rows = ortak.csv_oku(data / "ids_val.csv")
    train_patients = np.unique([r["hasta"] for r in train_rows])
    if set(train_patients).intersection(r["hasta"] for r in val_rows):
        raise ValueError("Training and validation patient overlap.")
    xt = np.load(data / "X_train.npy", mmap_mode="r")
    yt = np.load(data / "y_train.npy", mmap_mode="r")
    if not np.array_equal(y, yt[tuple(coords.T)]):
        raise ValueError("Training labels and coordinates differ.")
    held = np.random.default_rng(20261202).choice(train_patients, size=16, replace=False)
    sample_patient = np.array([train_rows[i]["hasta"] for i in coords[:, 0]])
    fit_rows = ~np.isin(sample_patient, held)
    held_indices = [i for i, r in enumerate(train_rows) if r["hasta"] in set(held)]
    plan = dict(seed=20261202, inner_holdout_patients=held.tolist(),
                fit_patients=sorted(set(train_patients) - set(held)),
                candidates=list(COMPONENTS), l2=L2, thresholds=list(THRESHOLDS),
                training_sha256=source_hash)
    (out / "deney_plani.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    models = []
    checks = []
    for k in COMPONENTS:
        model, check = fit_model(features[fit_rows], y[fit_rows], k, baglam, training)
        np.savez_compressed(out / f"ic_egitim_pca{k}.npz", **model)
        prepare_inference(model, baglam)
        models.append(model)
        checks.append(check)
    inner, inner_counts, inner_patients, _ = evaluate(
        xt, yt, train_rows, held_indices, models, THRESHOLDS,
        baglam, doku, ortak, komsu, step13, "Inner holdout")
    selected = max(inner, key=lambda r: r["mean_patient_dice"])
    selection = dict(selected=selected, inner_results=inner, inner_training_checks=checks,
                     validation_used_for_selection=False, **plan)
    # Freeze the selection before accessing validation image arrays.
    (out / "egitim_icinden_secim.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("Frozen selection:", selected, flush=True)
    final_model, final_check = fit_model(features, y, selected["k"], baglam, training)
    final_model["egitim_sha256"] = source_hash
    np.savez_compressed(out / "secili_model.npz", **final_model)
    prepare_inference(final_model, baglam)
    with np.load(root / "ciktilar" / "12_baglam_deneyi" / "PCA20_karesel_LR.npz") as z:
        baseline = dict(z)
    prepare_inference(baseline, baglam)
    xv = np.load(data / "X_val.npy", mmap_mode="r")
    yv = np.load(data / "y_val.npy", mmap_mode="r")
    # Each model gets its preselected threshold, evaluated once below.
    results = []
    counts = []
    preview_sets = []
    for model, threshold, label in ((baseline, 0.85, "Previous"),
                                     (final_model, selected["threshold"], "Train-selected")):
        rec, total, patients, previews = evaluate(
            xv, yv, val_rows, list(range(len(val_rows))), [model], [threshold],
            baglam, doku, ortak, komsu, step13, label)
        results.append(rec[0])
        counts.append(total[0])
        preview_sets.append(previews)
    old_report = json.loads((root / "ciktilar" / "14_komsu_kesit" /
                             "komsu_kesit_sonucu.json").read_text(encoding="utf-8"))
    if abs(results[0]["mean_patient_dice"] -
           old_report["en_yuksek_ortalama_dice"]["ortalama_hasta_dice"]) > 1e-8:
        raise ValueError("Previous score could not be reproduced.")
    final = dict(inner_selection=selection, final_training_check=final_check,
                 previous=results[0], train_selected=results[1], test_used=False,
                 validation_patients=len(patients), validation_slices=len(val_rows))
    (out / "sonuc.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    patient_rows = []
    for label, totals in zip(("previous", "train_selected"), counts):
        for patient, values, dice in zip(patients, totals, komsu.dice(totals)):
            patient_rows.append([label, patient, float(dice), *values.tolist()])
    ortak.csv_yaz(out / "hasta_sonuclari.csv", ["model", "patient", "dice", "tp", "fp", "fn"], patient_rows)
    np.savez_compressed(out / "ic_kume_sayimlari.npz", counts=inner_counts, patients=inner_patients)
    print("Previous:", results[0], flush=True)
    print("Train-selected:", results[1], flush=True)
    fig, axes = plt.subplots(4, 4, figsize=(12, 10), layout="constrained")
    for axis, patient in zip(axes.ravel(), patients):
        index, prediction = preview_sets[1][0, patient]
        ref = yv[index].astype(bool)
        axis.imshow(xv[index], cmap="gray", vmin=0, vmax=1)
        overlay = np.zeros((256, 256, 4))
        overlay[ref & prediction] = (0, 1, 0, .65)
        overlay[prediction & ~ref] = (1, 0, 0, .65)
        overlay[ref & ~prediction] = (0, .6, 1, .65)
        axis.imshow(overlay)
        axis.set_title(patient, fontsize=8)
        axis.axis("off")
    fig.suptitle("Train-selected PCA + quadratic logistic | Green TP | Red FP | Blue FN")
    fig.savefig(out / "hata_haritasi.png", dpi=150)
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args())

