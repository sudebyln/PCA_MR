from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


PROJE_KLASORU = Path(__file__).resolve().parent
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"

NEGATIF_KATSAYISI = 3
BILESEN_SAYISI = 10

L2_KATSAYISI = 0.01
OGRENME_ORANI = 1.0
EN_FAZLA_ADIM = 2000
GRADYAN_TOLERANSI = 1e-6


def sigmoid(skor):
    # Sayısal taşmayı önleyen sigmoid hesabı.
    return np.exp(-np.logaddexp(0.0, -skor))


def kayip_ve_gradyan(A, etiket, w, b, l2):
    skor = A @ w + b
    p = sigmoid(skor)

    # Ortalama çapraz entropinin sayısal olarak kararlı hesabı.
    kayip = np.mean(
        np.logaddexp(0.0, skor) - etiket * skor
    )

    # L2 düzenlileştirme; b bu terime dahil değil.
    kayip += 0.5 * l2 * np.dot(w, w)

    fark = p - etiket
    dw = A.T @ fark / len(etiket) + l2 * w
    db = fark.mean()

    return float(kayip), dw, float(db)


# 1. Eğitimden oluşturulmuş PCA dosyasını yükle.
kaynak = (
    CIKTI_KLASORU
    / f"pca_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
)

with np.load(kaynak) as veri:
    Z = veri["Z"].astype(np.float64)
    y = veri["y"].astype(np.float64)
    pca_ortalama = veri["ortalama"]
    pca_bilesenler = veri["bilesenler"]

assert Z.shape == (len(y), BILESEN_SAYISI)
assert np.isfinite(Z).all()
assert np.isin(y, [0, 1]).all()


# 2. PCA skorlarını yalnızca eğitimden hesaplanan değerlerle ölçekle.
z_ortalama = Z.mean(axis=0)
z_olcek = Z.std(axis=0)

# Sıfıra bölünmeyi önle.
z_olcek = np.where(z_olcek > 1e-8, z_olcek, 1.0)

A = (Z - z_ortalama) / z_olcek


# 3. Gradyanları küçük bir eğitim alt örneğinde kontrol et.
rng = np.random.default_rng(42)
secim = rng.choice(
    len(y), size=min(256, len(y)), replace=False
)

kontrol_A = A[secim]
kontrol_y = y[secim]

# İlk 10 değer w, son değer b.
theta = rng.normal(0, 0.1, size=BILESEN_SAYISI + 1)

_, dw, db = kayip_ve_gradyan(
    kontrol_A, kontrol_y,
    theta[:-1], theta[-1], L2_KATSAYISI
)

analitik = np.r_[dw, db]
sayisal = np.zeros_like(theta)
epsilon = 1e-5

# Her parametreyi biraz artırıp azaltarak türevi yaklaşık hesapla.
for j in range(len(theta)):
    arti = theta.copy()
    eksi = theta.copy()

    arti[j] += epsilon
    eksi[j] -= epsilon

    L_arti = kayip_ve_gradyan(
        kontrol_A, kontrol_y,
        arti[:-1], arti[-1], L2_KATSAYISI
    )[0]

    L_eksi = kayip_ve_gradyan(
        kontrol_A, kontrol_y,
        eksi[:-1], eksi[-1], L2_KATSAYISI
    )[0]

    sayisal[j] = (L_arti - L_eksi) / (2 * epsilon)

goreli_hata = np.linalg.norm(analitik - sayisal) / max(
    1e-12,
    np.linalg.norm(analitik) + np.linalg.norm(sayisal)
)

print("Gradyan kontrolu goreli hata:", goreli_hata)

assert goreli_hata < 1e-6, "Gradyan kontrolu gecmedi."
print("GRADYAN KONTROLU GECTI.")


# 4. Ağırlıkları başlat.
w = np.zeros(BILESEN_SAYISI, dtype=np.float64)
b = 0.0

kayip_gecmisi = []
yakinsadi = False


# 5. Tam yığın gradyan inişiyle eğit.
# Her güncellemede bütün eğitim örnekleri kullanılır.
for adim in range(EN_FAZLA_ADIM + 1):
    kayip, dw, db = kayip_ve_gradyan(
        A, y, w, b, L2_KATSAYISI
    )

    gradyan_normu = np.linalg.norm(np.r_[dw, db])

    assert np.isfinite(kayip) and np.isfinite(gradyan_normu)
    kayip_gecmisi.append(kayip)

    if adim % 100 == 0:
        print(
            f"Adim {adim}: kayip={kayip:.6f}, "
            f"gradyan={gradyan_normu:.3e}"
        )

    # Gradyan yeterince küçüldüğünde dur.
    if gradyan_normu < GRADYAN_TOLERANSI:
        yakinsadi = True
        break

    if adim == EN_FAZLA_ADIM:
        break

    # Parametreleri gradyanın ters yönünde güncelle.
    w -= OGRENME_ORANI * dw
    b -= OGRENME_ORANI * db


# 6. Tahmin için gereken bütün dönüşümleri ve ağırlıkları kaydet.
hedef = (
    CIKTI_KLASORU
    / f"lojistik_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
)

np.savez_compressed(
    hedef,
    w=w,
    b=b,
    pca_ortalama=pca_ortalama,
    pca_bilesenler=pca_bilesenler,
    z_ortalama=z_ortalama,
    z_olcek=z_olcek,
    l2=L2_KATSAYISI,
    ogrenme_orani=OGRENME_ORANI,
    negatif_katsayisi=NEGATIF_KATSAYISI,
    bilesen_sayisi=BILESEN_SAYISI,
    kayip_gecmisi=np.array(kayip_gecmisi),
    adim=adim,
    en_fazla_adim=EN_FAZLA_ADIM,
    gradyan_toleransi=GRADYAN_TOLERANSI,
    son_gradyan_normu=gradyan_normu,
    yakinsadi=yakinsadi,
    gradyan_kontrol_hatasi=goreli_hata
)

print("\nBaslangic kaybi:", kayip_gecmisi[0])
print("Son kayip:", kayip_gecmisi[-1])
print("Guncelleme sayisi:", adim)
print("Son gradyan normu:", gradyan_normu)
print("Yakinsadi mi:", yakinsadi)
print("Kaydedildi:", hedef)


# 7. Eğitim kaybını çiz.
plt.figure(figsize=(8, 5))
plt.plot(kayip_gecmisi)
plt.xlabel("Gradyan inişi adımı")
plt.ylabel("Ortalama BCE + L2")
plt.title(
    f"Lojistik regresyon eğitimi — örnekleme 1:{NEGATIF_KATSAYISI}"
)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    CIKTI_KLASORU
    / f"egitim_kaybi_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.png",
    dpi=180
)

plt.show()