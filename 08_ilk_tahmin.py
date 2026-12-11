from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view


PROJE_KLASORU = Path(__file__).resolve().parent
VERI_KLASORU = PROJE_KLASORU / "veri_hazir"
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"

NEGATIF_KATSAYISI = 1
BILESEN_SAYISI = 10

ESIK = 0.5
BATCH_BOYUTU = 4096


def olasilik_haritasi_uret(goruntu, model):
    # Bu fonksiyon gerçek maskeyi ALMAZ.
    h, w = goruntu.shape

    dolgulu = np.pad(goruntu, 3, mode="reflect")
    pencereler = sliding_window_view(dolgulu, (7, 7))

    olasiliklar = np.empty(h * w, dtype=np.float32)

    # Belleği sınırlamak için pikselleri parçalar hâlinde işle.
    for bas in range(0, h * w, BATCH_BOYUTU):
        son = min(bas + BATCH_BOYUTU, h * w)

        satir, sutun = np.divmod(np.arange(bas, son), w)

        X = (
            pencereler[satir, sutun]
            .reshape(-1, 49)
            .astype(np.float64)
        )

        # Eğitimde öğrenilmiş PCA dönüşümü.
        Z = (
            (X - model["pca_ortalama"])
            @ model["pca_bilesenler"]
        )

        # Eğitimde öğrenilmiş standartlaştırma.
        A = (Z - model["z_ortalama"]) / model["z_olcek"]

        # Öğrenilmiş ağırlıklarla skor ve sigmoid.
        skor = A @ model["w"] + float(model["b"])
        olasiliklar[bas:son] = np.exp(
            -np.logaddexp(0.0, -skor)
        )

    return olasiliklar.reshape(h, w)


# 1. Kendi eğittiğimiz modeli yükle.
model_yolu = (
    CIKTI_KLASORU
    / f"lojistik_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
)

with np.load(model_yolu) as dosya:
    anahtarlar = [
        "w", "b",
        "pca_ortalama", "pca_bilesenler",
        "z_ortalama", "z_olcek"
    ]
    model = {k: dosya[k] for k in anahtarlar}


# 2. Doğrulama görüntülerini ve referans maskelerini aç.
X_val = np.load(
    VERI_KLASORU / "X_val.npy", mmap_mode="r"
)
y_val = np.load(
    VERI_KLASORU / "y_val.npy", mmap_mode="r"
)

assert X_val.shape == y_val.shape
assert X_val.shape[1:] == (256, 256)


# 3. Eğitim ve doğrulama hastalarının ayrı olduğunu kontrol et.
with open(
    VERI_KLASORU / "ids_train.csv",
    encoding="utf-8-sig", newline=""
) as f:
    egitim_hastalari = {k["hasta"] for k in csv.DictReader(f)}

with open(
    VERI_KLASORU / "ids_val.csv",
    encoding="utf-8-sig", newline=""
) as f:
    val_kayitlari = list(csv.DictReader(f))

val_hastalari = {k["hasta"] for k in val_kayitlari}

assert egitim_hastalari.isdisjoint(val_hastalari)
assert len(val_kayitlari) == len(X_val)
assert [int(k["sira"]) for k in val_kayitlari] == list(
    range(len(X_val))
)


# 4. Gösterim için ilk pozitif referanslı doğrulama kesitini seç.
# Bu seçim yalnızca hangi örneği göstereceğimizi belirliyor.
indeks = next(
    (i for i in range(len(y_val)) if np.any(y_val[i] == 1)),
    None
)

if indeks is None:
    raise ValueError("Pozitif referanslı doğrulama kesiti yok.")

goruntu = X_val[indeks]
gercek_maske = y_val[indeks]


# 5. Yalnızca görüntüden tahmin üret.
# Yeniden PCA öğrenilmiyor veya model eğitilmiyor.
olasilik = olasilik_haritasi_uret(goruntu, model)
tahmin = (olasilik >= ESIK).astype(np.uint8)

assert np.isfinite(olasilik).all()
assert ((olasilik >= 0) & (olasilik <= 1)).all()


# 6. Tahmin tamamlandıktan sonra gerçek maskeyle karşılaştır.
gt = gercek_maske.astype(bool)
pr = tahmin.astype(bool)

tp = int(np.logical_and(gt, pr).sum())
fp = int(np.logical_and(~gt, pr).sum())
fn = int(np.logical_and(gt, ~pr).sum())

dice = (
    1.0 if 2 * tp + fp + fn == 0
    else 2 * tp / (2 * tp + fp + fn)
)

iou = (
    1.0 if tp + fp + fn == 0
    else tp / (tp + fp + fn)
)

duyarlilik = (
    np.nan if tp + fn == 0
    else tp / (tp + fn)
)

print("Eğitim/doğrulama hasta örtüşmesi: YOK")
print("Doğrulama kesit indeksi:", indeks)
print("Gösterim eşiği:", ESIK)
print("Gerçek pozitif piksel:", int(gt.sum()))
print("Tahmin edilen pozitif piksel:", int(pr.sum()))
print("TP:", tp, "FP:", fp, "FN:", fn)

print(f"Bu kesitin Dice değeri: {dice:.4f}")
print(f"Bu kesitin IoU değeri: {iou:.4f}")
print(f"Bu kesitin duyarlılığı: {duyarlilik:.4f}")


# 7. Tek kesitlik gösterim sonuçlarını kaydet.
ad = (
    f"demo_val_1_{NEGATIF_KATSAYISI}"
    f"_k{BILESEN_SAYISI}_kesit{indeks}"
)

np.savez_compressed(
    CIKTI_KLASORU / f"{ad}.npz",
    olasilik=olasilik,
    tahmin=tahmin,
    gercek_maske=gercek_maske,
    kesit_indeksi=indeks,
    esik=ESIK,
    tp=tp, fp=fp, fn=fn,
    dice=dice,
    iou=iou,
    duyarlilik=duyarlilik
)


# 8. Giriş, gerçek maske ve model çıktılarını göster.
fig, eksenler = plt.subplots(1, 4, figsize=(16, 4))

eksenler[0].imshow(goruntu, cmap="gray", vmin=0, vmax=1)
eksenler[0].set_title("Doğrulama MR")

eksenler[1].imshow(
    gercek_maske, cmap="gray", vmin=0, vmax=1
)
eksenler[1].set_title("Gerçek maske")

renk = eksenler[2].imshow(
    olasilik, cmap="magma", vmin=0, vmax=1
)
eksenler[2].set_title("Model olasılık haritası")
fig.colorbar(
    renk, ax=eksenler[2], fraction=0.046, pad=0.04
)

eksenler[3].imshow(tahmin, cmap="gray", vmin=0, vmax=1)
eksenler[3].set_title(f"Tahmin — eşik {ESIK:.2f}")

for eksen in eksenler:
    eksen.axis("off")

plt.tight_layout()
plt.savefig(CIKTI_KLASORU / f"{ad}.png", dpi=180)
plt.show()