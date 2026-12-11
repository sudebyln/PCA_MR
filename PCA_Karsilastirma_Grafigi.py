"""34–36. deneylerin hasta bazlı sonuçlarından karşılaştırma grafiği üretir."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


EXPERIMENTS = (
    ("34_uzamsal", "34 · Mevcut model", "#6b8198"),
    ("35_dengeli", "35 · Örnek ağırlıkları", "#1b7697"),
    ("36_sureklilik", "36 · Kesit sürekliliği", "#236950"),
)


def read_results(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        patients = {}
        for row in csv.DictReader(source):
            patient = row["hasta"]
            if patient in patients:
                raise ValueError(f"{path}: hasta tekrarı ({patient})")
            patients[patient] = [float(row[key]) for key in ("dice", "duyarlilik", "kesinlik")]
        if not patients:
            raise ValueError(f"{path}: hasta sonucu bulunamadı")
    return patients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--sonuclar", type=Path, default=root / "ciktilar")
    parser.add_argument("--grafiksiz", action="store_true", help="PNG kaydet ve pencere açma")
    args = parser.parse_args()

    experiments = []
    patient_ids = None
    for folder, label, color in EXPERIMENTS:
        patients = read_results(args.sonuclar / folder / "hasta_sonuclari.csv")
        if patient_ids is None:
            patient_ids = patients.keys()
        elif patients.keys() != patient_ids:
            parser.error("Üç deneyde aynı doğrulama hastalarının sonuçları gerekli.")
        averages = [100 * mean(column) for column in zip(*patients.values())]
        experiments.append((label, color, averages))

    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    positions = range(3)
    for offset, (label, color, averages) in enumerate(experiments, start=-1):
        bars = ax.bar([x + offset * .24 for x in positions], averages,
                      width=.22, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in averages], padding=3)
        print(label, " | ", " / ".join(f"%{v:.2f}".replace(".", ",") for v in averages))

    ax.axhline(80, color="#a64b32", ls="--", lw=1.5, label="%80 hedefi")
    ax.set_xticks(positions, ["Dice", "Duyarlılık", "Kesinlik"])
    ax.set(ylim=(0, 100), ylabel="Hasta başına ortalama (%)",
           title=f"PCA + lojistik regresyon | {len(patient_ids)} geliştirme doğrulama hastası")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    output = root / "PCA_Olcum_Karsilastirmasi.png"
    fig.savefig(output, dpi=150)
    print(f"PNG kaydedildi: {output}")
    if not args.grafiksiz:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
