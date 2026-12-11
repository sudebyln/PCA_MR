from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# 1. Eğitim verisini aç.
PROJE_KLASORU = Path(__file__).resolve().parent
VERI_KLASORU = PROJE_KLASORU / "veri_hazir"

X_train = np.load(VERI_KLASORU / "X_train.npy", mmap_mode="r")
y_train = np.load(VERI_KLASORU / "y_train.npy", mmap_mode="r")

goruntu = X_train[10]
maske = y_train[10]


# 2. Gösterim için, maskesi 1 olan bir merkez piksel seç.
pozitif_konumlar = np.argwhere(maske == 1)

satir, sutun = pozitif_konumlar[len(pozitif_konumlar) // 2]


# 3. Kenar piksellerinden de yama çıkarabilmek için dolgu ekle.
# 7×7 yamanın merkezi etrafında her yönde 3 piksel bulunur.
dolgulu_goruntu = np.pad(goruntu, pad_width=3, mode="reflect")


# 4. Seçilen merkez etrafındaki 7×7 yamayı al.
# Dolgu nedeniyle orijinal merkez artık (satir+3, sutun+3).
yama = dolgulu_goruntu[satir:satir + 7, sutun:sutun + 7]


# 5. Yamayı 49 sayılık vektöre dönüştür.
x = yama.reshape(49)

# Yamanın etiketi, orijinal merkez pikselin maske değeridir.
y = int(maske[satir, sutun])


# 6. Doğru merkezi ve boyutu aldığımızı kontrol et.
assert yama.shape == (7, 7)
assert yama[3, 3] == goruntu[satir, sutun]

print("Merkez konumu (satır, sütun):", (int(satir), int(sutun)))
print("Yamanın boyutu:", yama.shape)
print("Özellik vektörünün boyutu:", x.shape)
print("Yamanın etiketi:", y)

print("\n7×7 yama değerleri:")
print(np.round(yama, 3))

print("\n49 sayılık özellik vektörü:")
print(np.round(x, 3))


# 7. Yamanın görüntüdeki yerini ve büyütülmüş hâlini göster.
fig, eksenler = plt.subplots(1, 2, figsize=(10, 5))

eksenler[0].imshow(goruntu, cmap="gray", vmin=0, vmax=1)
eksenler[0].add_patch(
    Rectangle(
        (sutun - 3.5, satir - 3.5),
        width=7,
        height=7,
        edgecolor="red",
        facecolor="none",
        linewidth=2
    )
)
eksenler[0].set_title("Seçilen 7×7 yamanın konumu")
eksenler[0].axis("off")

eksenler[1].imshow(
    yama,
    cmap="gray",
    vmin=0,
    vmax=1,
    interpolation="nearest"
)
eksenler[1].scatter(3, 3, color="red", marker="x", s=100)
eksenler[1].set_title(f"Büyütülmüş yama — merkez etiketi: {y}")
eksenler[1].set_xticks(range(7))
eksenler[1].set_yticks(range(7))

plt.tight_layout()
plt.savefig(PROJE_KLASORU / "ilk_yama.png", dpi=180)
plt.show()