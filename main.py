from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# 1. Dosyaların bulunduğu klasörü belirle.
PROJE_KLASORU = Path(__file__).resolve().parent
VERI_KLASORU = PROJE_KLASORU / "veri_hazir"


# 2. Yalnızca eğitim görüntülerini ve maskelerini yükle.
# mmap_mode, bütün veriyi bir kerede RAM'e kopyalamayı önler.
X_train = np.load(
    VERI_KLASORU / "X_train.npy",
    mmap_mode="r"
)

y_train = np.load(
    VERI_KLASORU / "y_train.npy",
    mmap_mode="r"
)


# 3. Görüntü ve maske dizilerinin boyutları aynı olmalı.
assert X_train.shape == y_train.shape

print("Eğitim görüntülerinin boyutu:", X_train.shape)
print("Eğitim maskelerinin boyutu:", y_train.shape)


# 4. Örnek olarak 11. eğitim kesitini seç.
# Python'da sayma 0'dan başladığı için indeksi 10.
indeks = 10

goruntu = X_train[indeks]
maske = y_train[indeks]


# 5. Seçtiğimiz kesitin sayısal özelliklerini incele.
print("Seçilen görüntünün boyutu:", goruntu.shape)
print("Görüntünün veri türü:", goruntu.dtype)
print("En küçük yoğunluk:", float(goruntu.min()))
print("En büyük yoğunluk:", float(goruntu.max()))
print("Maskenin aldığı değerler:", np.unique(maske))
print("İşaretli tümör pikseli sayısı:", int(maske.sum()))


# 6. Görüntüyü, maskeyi ve üst üste görünümünü çiz.
fig, eksenler = plt.subplots(1, 3, figsize=(12, 4))

eksenler[0].imshow(goruntu, cmap="gray", vmin=0, vmax=1)
eksenler[0].set_title("FLAIR MR görüntüsü")

eksenler[1].imshow(maske, cmap="gray", vmin=0, vmax=1)
eksenler[1].set_title("Gerçek maske")

eksenler[2].imshow(goruntu, cmap="gray", vmin=0, vmax=1)

# Maskenin yalnızca 1 olan piksellerini renkli göster.
renkli_maske = np.ma.masked_where(maske == 0, maske)

eksenler[2].imshow(
    renkli_maske,
    cmap="autumn",
    alpha=0.45,
    vmin=0,
    vmax=1
)
eksenler[2].set_title("MR üzerinde işaretli bölge")

for eksen in eksenler:
    eksen.axis("off")

plt.tight_layout()

# Görseli proje klasörüne de kaydet.
plt.savefig(
    PROJE_KLASORU / "ilk_mr_maske.png",
    dpi=180,
    bbox_inches="tight"
)

plt.show()