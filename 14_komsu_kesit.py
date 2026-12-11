"""Compare through-slice mask cleanup on the existing validation split.

Run from the project folder: python 14_komsu_kesit.py
Requires completed steps 12 and 13. No model is retrained.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits


BASE_THRESHOLD = 0.90
THRESHOLDS = (0.85, 0.90, 0.95)
SMALL_LESION = 256
METHODS_3D = ("3B en büyük", "3B kalıcı bölgeler", "3B yüksek güvenli bölgeler")
METHODS = (
    ("Ham", BASE_THRESHOLD),
    ("2B en büyük", BASE_THRESHOLD),
    *((name, threshold) for name in METHODS_3D for threshold in THRESHOLDS),
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def consecutive_runs(rows):
    """Use the original slice number within each patient and scan."""
    scans = {}
    for index, row in enumerate(rows):
        key = (row["hasta"], row["vaka_klasoru"])
        scans.setdefault(key, []).append((int(row["kesit_no"]), index))
    for (patient, _), entries in scans.items():
        entries.sort()
        slices = np.asarray(entries)
        steps = np.diff(slices[:, 0])
        if np.any(steps == 0):
            raise ValueError(f"Bir taramada yinelenen kesit numarası var: {patient}")
        for run in np.split(slices[:, 1], np.flatnonzero(steps > 1) + 1):
            yield patient, run


def prediction_masks(probability, step13):
    # Smooth each slice in-plane, exactly as in step 13.
    smooth = ndi.gaussian_filter(probability, sigma=(0, 1, 1), mode="mirror")
    yield ("Ham", BASE_THRESHOLD), probability >= BASE_THRESHOLD
    yield ("2B en büyük", BASE_THRESHOLD), np.stack([
        step13.temizle(image >= BASE_THRESHOLD, "gauss1_en_buyuk")
        for image in smooth
    ])

    structure = np.ones((3, 3, 3), dtype=bool)
    for threshold in THRESHOLDS:
        mask = smooth >= threshold
        labels, total = ndi.label(mask, structure=structure)
        counts = np.bincount(labels.ravel(), minlength=total + 1)
        volumes = counts[1:]
        largest = np.zeros(total + 1, dtype=bool)
        if total:
            largest[1 + int(volumes.argmax())] = True
        yield (METHODS_3D[0], threshold), largest[labels]

        spans = np.array([box[0].stop - box[0].start for box in ndi.find_objects(labels)])
        persistent = np.r_[False, (spans >= 3) & (volumes >= 128)]
        yield (METHODS_3D[1], threshold), persistent[labels]

        # A retained component must also contain voxels above a fixed high threshold.
        # Support is counted from this scan's model outputs alone.
        seed_counts = np.bincount(labels[smooth >= 0.97], minlength=total + 1)
        yield (METHODS_3D[2], threshold), (persistent & (seed_counts >= 16))[labels]


def pixel_counts(prediction, reference):
    tp = np.count_nonzero(prediction & reference, axis=(1, 2))
    fp = np.count_nonzero(prediction, axis=(1, 2)) - tp
    fn = np.count_nonzero(reference, axis=(1, 2)) - tp
    return np.stack((tp, fp, fn), axis=-1)


def dice(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.ones_like(tp, dtype=float), where=denominator > 0)


def save_preview(output, image, reference, examples, selected, summary, demo_index):
    choices = [METHODS[0], METHODS[1], selected]
    panels = [image, reference] + [examples[key] for key in choices]
    titles = ["MR", "Gerçek maske"] + [
        f"{key[0]} · eşik {key[1]:.2f}\nKesit Dice = {summary[key]['ornek_kesit_dice']:.3f}"
        for key in choices
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    for axis, panel, title in zip(axes, panels, titles):
        axis.imshow(panel, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"İlk pozitif doğrulama kesiti ({demo_index})")
    fig.tight_layout()
    fig.savefig(output / "ayni_kesit_karsilastirmasi.png", dpi=180)


def run(args):
    root = Path(__file__).resolve().parent
    data = root / "veri_hazir"
    outputs = root / "ciktilar"
    models = outputs / "12_baglam_deneyi"
    out = outputs / "14_komsu_kesit"

    spec = importlib.util.spec_from_file_location("step13", root / "13_son_islem.py")
    step13 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step13)
    baglam = step13.modul("baglam12", root / "12_baglam_deneyi.py")
    doku = step13.modul("doku11", root / "11_doku_ozellikleri.py")
    ortak = step13.modul("ortak09", root / "09_dogrulama.py")

    model_report = load_json(models / "baglam_sonucu.json")
    baseline_report = load_json(outputs / "13_son_islem" / "son_islem_sonucu.json")
    model_path = models / model_report["secili"]["model_dosyasi"]
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_hash != baseline_report["model_sha256"]:
        raise ValueError("12. deneyin modeli değişmiş. Önce 13. adımı yeniden çalıştırın.")
    with np.load(model_path) as archive:
        model = dict(archive)
    model["lin"], model["Q"], model["c0"] = baglam.hizli_skor_parametreleri(
        model["w"], float(model["b"]), model["phi_ortalama"], model["phi_olcek"],
        bool(model["karesel"]),
    )

    rows = ortak.csv_oku(data / "ids_val.csv")
    train = ortak.csv_oku(data / "ids_train.csv")
    patients, patient_ids = np.unique([row["hasta"] for row in rows], return_inverse=True)
    x = np.load(data / "X_val.npy", mmap_mode="r")
    y = np.load(data / "y_val.npy", mmap_mode="r")
    if x.shape != y.shape or [int(row["sira"]) for row in rows] != list(range(len(x))):
        raise ValueError("Doğrulama dizileri ile kesit listesi eşleşmiyor.")
    if {row["hasta"] for row in train}.intersection(patients):
        raise ValueError("Eğitim ve doğrulama hasta listeleri örtüşüyor.")
    print(f"{len(patients)} doğrulama hastası, {len(x)} kesit.", flush=True)

    demo_index = next(i for i, row in enumerate(rows) if int(row["tumor_piksel"]) > 0)
    counts = {key: np.zeros((len(rows), 3), dtype=np.int64) for key in METHODS}
    examples = {}
    processed = 0
    for patient, indices in consecutive_runs(rows):
        probabilities = np.stack([step13.tahmin_et(x[i], model, baglam, doku) for i in indices])
        reference = y[indices].astype(bool)
        demo_local = np.flatnonzero(indices == demo_index)
        for key, mask in prediction_masks(probabilities, step13):
            counts[key][indices] = pixel_counts(mask, reference)
            if demo_local.size:
                examples[key] = mask[demo_local.item()].copy()
        processed += len(indices)
        print(f"İşlenen kesit: {processed}/{len(rows)}", flush=True)

    summary = {}
    patient_results = {}
    true_pixels = np.array([int(row["tumor_piksel"]) for row in rows])
    small = (true_pixels > 0) & (true_pixels <= SMALL_LESION)
    for key, values in counts.items():
        if not np.array_equal(values[:, 0] + values[:, 2], true_pixels):
            raise ValueError("Referans maske piksel sayıları kesit listesiyle eşleşmiyor.")
        pooled = np.zeros((len(patients), 3), dtype=np.int64)
        np.add.at(pooled, patient_ids, values)
        patient_results[key] = dice(pooled)
        positive = pooled[:, 0] + pooled[:, 2] > 0
        summary[key] = {
            "yontem": key[0],
            "esik": key[1],
            "ortalama_hasta_dice": float(patient_results[key][positive].mean()),
            "ornek_kesit_dice": float(dice(values[demo_index])),
            "ornek_kesit_tp_fp_fn": values[demo_index].tolist(),
            "kucuk_pozitif_kesitte_sifir_ortusme": int(np.count_nonzero(small & (values[:, 0] == 0))),
        }

    baseline_values = (model_report["secili"], baseline_report["secili"])
    for key, previous in zip(METHODS[:2], baseline_values):
        if not np.isclose(summary[key]["ortalama_hasta_dice"], previous["ortalama_hasta_dice"], atol=1e-8, rtol=0):
            raise ValueError(f"Önceki adımın Dice değeri yeniden üretilemedi: {key}")

    selected = max(METHODS, key=lambda key: summary[key]["ortalama_hasta_dice"])
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "hasta_sayisi": len(patients),
        "kesit_sayisi": len(rows),
        "ornek_kesit_indeksi": demo_index,
        "kucuk_pozitif_kesit_sayisi": int(small.sum()),
        "kucuk_kesit_piksel_ust_siniri": SMALL_LESION,
        "test_kullanildi": False,
        "model_sha256": model_hash,
        "en_yuksek_ortalama_dice": summary[selected],
        "adaylar": list(summary.values()),
    }
    (out / "komsu_kesit_sonucu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "hasta_dice.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["yontem", "esik", "hasta", "dice"])
        for key in METHODS:
            writer.writerows([*key, patient, score] for patient, score in zip(patients, patient_results[key]))
    save_preview(out, x[demo_index], y[demo_index], examples, selected, summary, demo_index)

    print(f"Örnek kesit: {demo_index}. Küçük pozitif kesit sayısı: {small.sum()}.")
    for key, metrics in summary.items():
        print(f"{key[0]:26s} t={key[1]:.2f} | hasta Dice={metrics['ortalama_hasta_dice']:.4f} "
              f"| örnek kesit Dice={metrics['ornek_kesit_dice']:.4f} "
              f"| küçük kesitte sıfır örtüşme={metrics['kucuk_pozitif_kesitte_sifir_ortusme']}")
    print(f"Çıktılar: {out}")
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args())

