"""34. deneyin bir doğrulama MR kesitini yeniden tahmin eder ve gösterir."""
import argparse
from pathlib import Path
import csv
import importlib
import json

import joblib
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from threadpoolctl import threadpool_limits

experiment = importlib.import_module("34_uzamsal")
workspace = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--proje", type=Path, default=Path.cwd())
parser.add_argument("--onceki", type=Path, default=workspace / "ciktilar/32_hasta")
parser.add_argument("--deney34", type=Path, default=workspace / "ciktilar/34_uzamsal")
parser.add_argument("--hasta", default="TCGA_DU_6404")
parser.add_argument("--grafiksiz", action="store_true")
args = parser.parse_args()
root = args.proje
patient = args.hasta
with threadpool_limits(2):
    base = experiment.exp32.base
    region, adj, plan, quality, _, val = base.ortam_hazirla(root)
    records = base.kayitlari_oku(root, region, adj, plan, val, "dogrulama")
    record, = [r for r in records if r["patient"] == patient]
    ids = record["indices"]
    seed = experiment.exp32.old.seed_mask(record, quality)
    files = list((args.onceki / "maps").glob("val_" + patient + "_*.npz"))
    map_path, = files
    with np.load(map_path) as data:
        assert np.array_equal(data["indices"], ids)
        prob = data["prob"].astype("f") / 255
    X, Y = experiment.exp32.old.arrays(root, "val")
    images, refs = X[ids], Y[ids].astype(bool)
    model = joblib.load(args.onceki / "sinir_modeli.joblib")["model"]
    rule = json.loads((args.deney34 / "egitim_secimi.json").read_text())
    box, scores = experiment.extract(images, prob, seed, experiment.exp33.predictor(model))
    predictions = np.zeros_like(seed)
    predictions[box] = experiment.filters(seed[box], scores, rule["threshold"], rule["method"])

    total = experiment.exp32.counts(predictions, refs)
    with (args.deney34 / "hasta_sonuclari.csv").open(encoding="utf-8-sig") as source:
        previous, = [r for r in csv.DictReader(source) if r["hasta"] == patient]
    assert total == [int(previous[key]) for key in ("tp", "fp", "fn")]
    k = int(np.argmax(refs.sum(axis=(1, 2))))
    gt, pred = refs[k], predictions[k]
    tp, fp, fn = experiment.exp32.counts(pred, gt)
    dice = 2 * tp / (2 * tp + fp + fn)
    slice_no = int(val[int(ids[k])]["kesit_no"])

colors = [(0.18, 0.85, 0.42), (0.98, 0.32, 0.23), (0.20, 0.59, 1.0)]
overlay = np.zeros((*gt.shape, 4))
for mask, color in zip((gt & pred, ~gt & pred, gt & ~pred), colors):
    overlay[mask] = (*color, .7)
fig, axes = plt.subplots(1, 4, figsize=(12.6, 4.6))
for ax, label, im in zip(axes, ("FLAIR MR", "Gerçek maske", "34. deneyin tahmini",
                                "MR üzerinde karşılaştırma"), (images[k], gt, pred, images[k])):
    ax.imshow(im, cmap="gray", vmin=0, vmax=1)
    ax.set_title(label, fontsize=12)
    ax.axis("off")
axes[-1].imshow(overlay)
fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(
    colors, (f"Örtüşen · {tp} piksel", f"Fazla · {fp} piksel", f"Kaçırılan · {fn} piksel"))],
    loc="lower center", bbox_to_anchor=(.5, .025), ncol=3, frameon=False, fontsize=10)
pct = lambda value: f"%{100 * float(value):.2f}".replace(".", ",")
fig.suptitle(f"34. deney · {patient.removeprefix('TCGA_')} · Kesit {slice_no}\n"
             f"Kesit Dice {pct(dice)}  |  Hasta Dice {pct(previous['dice'])}",
             fontsize=15, fontweight="bold")
fig.subplots_adjust(left=.025, right=.975, bottom=.13, top=.77, wspace=.12)
fig.savefig(workspace / f"Deney34_{patient.removeprefix('TCGA_').replace('_', '')}_Kesit.png", dpi=155)
print(dict(kesit=slice_no, tp=tp, fp=fp, fn=fn, dice=dice,
           duyarlilik=tp/(tp+fn), kesinlik=tp/(tp+fp), hasta_dice=previous["dice"]))


if not args.grafiksiz:
    plt.show()
plt.close(fig)
