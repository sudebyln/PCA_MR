from pathlib import Path

import numpy as np


PROJE_KLASORU = Path(__file__).resolve().parent
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"

NEGATIF_KATSAYISI = 3
BILESEN_SAYISI = 10


# 1. Aynı eğitim yamalarını yükle.
with np.load(
    CIKTI_KLASORU
    / f"egitim_yamalari_1_{NEGATIF_KATSAYISI}.npz"
) as veri:
    X = veri["X"].astype(np.float64)


# 2. Önceden hesapladığımız PCA sonuçlarını yükle.
with np.load(
    CIKTI_KLASORU
    / f"pca_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
) as model:
    ortalama = model["ortalama"]
    bilesenler = model["bilesenler"]
    ozdegerler = model["ozdegerler"]


# 3. Aynı eğitim ortalamasıyla merkezle.
X_merkez = X - ortalama
n = X_merkez.shape[0]


# 4. Merkezlenmiş veriye SVD uygula.
# full_matrices=False, gereksiz büyüklükte U oluşturmayı önler.
U, tekil_degerler, Vt = np.linalg.svd(
    X_merkez,
    full_matrices=False
)

print("U boyutu:", U.shape)
print("Tekil değerler dizisinin boyutu:", tekil_degerler.shape)
print("Vt boyutu:", Vt.shape)


# 5. Tekil değerlerden kovaryans özdeğerlerini hesapla.
svd_ozdegerleri = tekil_degerler ** 2 / (n - 1)

ozdeger_farki = np.max(
    np.abs(ozdegerler - svd_ozdegerleri)
)

print("\nEn büyük özdeğer farkı:", ozdeger_farki)


# 6. SVD'den ilk 10 PCA yönünü al.
svd_bilesenleri = Vt[:BILESEN_SAYISI].T

# Yönlerin işaretleri farklı olabilir.
# Bu yüzden tek tek elemanları değil, temsil ettikleri alt uzayı karşılaştır.
pca_izdusum = bilesenler @ bilesenler.T
svd_izdusum = svd_bilesenleri @ svd_bilesenleri.T

alt_uzay_farki = np.max(
    np.abs(pca_izdusum - svd_izdusum)
)

print("En büyük alt uzay izdüşüm farkı:", alt_uzay_farki)


# 7. İki hesaplama yolunun uyumunu kontrol et.
assert np.allclose(
    ozdegerler,
    svd_ozdegerleri,
    atol=1e-10,
    rtol=1e-7
), "Özdeğerler beklenen toleransta uyuşmuyor."

assert np.allclose(
    pca_izdusum,
    svd_izdusum,
    atol=1e-8,
    rtol=1e-7
), "Seçilen PCA alt uzayları uyuşmuyor."

print("\nKONTROL GEÇTİ: Kovaryans PCA ve SVD sonuçları uyumlu.")