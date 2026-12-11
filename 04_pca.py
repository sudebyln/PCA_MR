from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# 1. Ayarlar.
PROJE_KLASORU = Path(__file__).resolve().parent
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"

NEGATIF_KATSAYISI = 3
BILESEN_SAYISI = 10

kaynak = (
    CIKTI_KLASORU
    / f"egitim_yamalari_1_{NEGATIF_KATSAYISI}.npz"
)


# 2. Hazırladığımız eğitim yamalarını yükle.
with np.load(kaynak) as veri:
    # Matris hesaplarında daha yüksek sayısal hassasiyet kullan.
    X = veri["X"].astype(np.float64)
    y = veri["y"]
    konumlar = veri["konumlar"]

assert X.ndim == 2 and X.shape[1] == 49
assert len(X) == len(y)
assert np.isfinite(X).all()

print("Başlangıç X boyutu:", X.shape)


# 3. Sütun ortalamalarını hesapla ve merkezle.
ortalama = X.mean(axis=0)
X_merkez = X - ortalama

print("Ortalama vektörünün boyutu:", ortalama.shape)
print("İlk 5 sütun ortalaması:", ortalama[:5])

merkezleme_hatasi = np.max(np.abs(X_merkez.mean(axis=0)))
print("Merkezleme sonrası en büyük mutlak sütun ortalaması:",
      merkezleme_hatasi)


# 4. Kovaryans matrisini hesapla.
n = X.shape[0]
kovaryans = (X_merkez.T @ X_merkez) / (n - 1)

print("Kovaryans matrisinin boyutu:", kovaryans.shape)


# 5. Özdeğerleri ve özvektörleri hesapla.
ozdegerler, ozvektorler = np.linalg.eigh(kovaryans)

# Büyük özdeğerden küçüğe doğru sırala.
sira = np.argsort(ozdegerler)[::-1]
ozdegerler = ozdegerler[sira]
ozvektorler = ozvektorler[:, sira]


# 6. İlk 10 ana bileşeni seç.
bilesenler = ozvektorler[:, :BILESEN_SAYISI]

# Seçilen yönlerin birbirine dik ve birim uzunlukta olduğunu kontrol et.
assert np.allclose(
    bilesenler.T @ bilesenler,
    np.eye(BILESEN_SAYISI),
    atol=1e-10
)


# 7. Eğitim verisini yeni koordinatlara dönüştür.
Z = X_merkez @ bilesenler

print("Bileşen matrisinin boyutu:", bilesenler.shape)
print("PCA sonrası Z boyutu:", Z.shape)


# 8. Korunan varyans oranlarını hesapla.
# Yuvarlama kaynaklı çok küçük negatif özdeğerleri oran hesabında sıfırla.
varyanslar = np.maximum(ozdegerler, 0)
toplam_varyans = varyanslar.sum()

if toplam_varyans <= 0:
    raise ValueError("Veride PCA için pozitif varyans bulunamadı.")

varyans_oranlari = varyanslar / toplam_varyans
birikimli_varyans = np.cumsum(varyans_oranlari)

korunan_oran = birikimli_varyans[BILESEN_SAYISI - 1]

print(
    f"İlk {BILESEN_SAYISI} bileşenin koruduğu varyans: "
    f"%{100 * korunan_oran:.2f}"
)


# 9. Dönüşümü ve dönüştürülmüş eğitim verisini kaydet.
hedef = (
    CIKTI_KLASORU
    / f"pca_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
)

np.savez_compressed(
    hedef,
    Z=Z.astype(np.float32),
    y=y,
    konumlar=konumlar,
    ortalama=ortalama,
    bilesenler=bilesenler,
    ozdegerler=ozdegerler,
    varyans_oranlari=varyans_oranlari,
    negatif_katsayisi=NEGATIF_KATSAYISI,
    bilesen_sayisi=BILESEN_SAYISI
)

print("Kaydedildi:", hedef)


# 10. Bileşen sayısı arttıkça korunan varyansı göster.
plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, 50),
    100 * birikimli_varyans,
    marker=".",
    label="Birikimli açıklanan varyans"
)

plt.scatter(
    BILESEN_SAYISI,
    100 * korunan_oran,
    color="red",
    zorder=3,
    label=f"{BILESEN_SAYISI} bileşen: %{100 * korunan_oran:.2f}"
)

plt.xlabel("PCA bileşen sayısı")
plt.ylabel("Korunan varyans (%)")
plt.title(f"PCA varyans grafiği — örnekleme 1:{NEGATIF_KATSAYISI}")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    CIKTI_KLASORU / f"pca_varyans_1_{NEGATIF_KATSAYISI}.png",
    dpi=180
)

plt.show()