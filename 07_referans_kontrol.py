from pathlib import Path
import json

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression


PROJE_KLASORU = Path(__file__).resolve().parent
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"

NEGATIF_KATSAYISI = 3
BILESEN_SAYISI = 10


# 1. Aynı PCA eğitim verisini yükle.
with np.load(
    CIKTI_KLASORU
    / f"pca_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
) as veri:
    Z = veri["Z"].astype(np.float64)
    y = veri["y"].astype(np.float64)


# 2. Kendi eğittiğimiz modelin parametrelerini yükle.
with np.load(
    CIKTI_KLASORU
    / f"lojistik_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.npz"
) as model:
    w = model["w"]
    b = float(model["b"])
    z_ortalama = model["z_ortalama"]
    z_olcek = model["z_olcek"]
    l2 = float(model["l2"])

assert Z.shape == (len(y), BILESEN_SAYISI)
assert l2 > 0


# 3. Eğitimde kullandığımız standartlaştırmayı aynen uygula.
A = (Z - z_ortalama) / z_olcek


# 4. Aynı L2 düzenlileştirme kuvvetini sağlayan C'yi hesapla.
C_degeri = 1.0 / (len(y) * l2)

print("scikit-learn sürümü:", sklearn.__version__)
print("Eğitim örnek sayısı:", len(y))
print("Bizim L2 katsayımız:", l2)
print("Karşılık gelen C:", C_degeri)


# 5. Referans modeli aynı eğitim örnekleriyle eğit.
# Varsayılan L2 düzenlileştirme kullanılır.
referans = LogisticRegression(
    C=C_degeri,
    solver="lbfgs",
    fit_intercept=True,
    class_weight=None,
    tol=1e-10,
    max_iter=2000
)

referans.fit(A, y)

w_ref = referans.coef_[0]
b_ref = float(referans.intercept_[0])


# 6. İki modeli aynı amaç fonksiyonuyla değerlendir.
def amac_fonksiyonu(w, b):
    skor = A @ w + b

    bce = np.mean(
        np.logaddexp(0.0, skor) - y * skor
    )

    return float(bce + 0.5 * l2 * np.dot(w, w))


bizim_kayip = amac_fonksiyonu(w, b)
referans_kayip = amac_fonksiyonu(w_ref, b_ref)

bizim_skor = A @ w + b
bizim_p = np.exp(-np.logaddexp(0.0, -bizim_skor))
referans_p = referans.predict_proba(A)[:, 1]

kayip_farki = abs(bizim_kayip - referans_kayip)
agirlik_farki = float(np.max(np.abs(w - w_ref)))
sabit_farki = abs(b - b_ref)
olasilik_farki = float(
    np.max(np.abs(bizim_p - referans_p))
)


# 7. Referans çözümün gradyan normunu da kontrol et.
fark = referans_p - y
dw_ref = A.T @ fark / len(y) + l2 * w_ref
db_ref = fark.mean()

referans_gradyan_normu = float(
    np.linalg.norm(np.r_[dw_ref, db_ref])
)


# 8. Karşılaştırma sonuçlarını kaydet.
kontrol_gecti = bool(
    kayip_farki < 1e-8
    and olasilik_farki < 1e-4
    and referans_gradyan_normu < 1e-6
)

rapor = {
    "scikit_learn_surumu": sklearn.__version__,
    "negatif_katsayisi": NEGATIF_KATSAYISI,
    "bilesen_sayisi": BILESEN_SAYISI,
    "egitim_ornek_sayisi": len(y),
    "l2": l2,
    "C": C_degeri,
    "bizim_kayip": bizim_kayip,
    "referans_kayip": referans_kayip,
    "mutlak_kayip_farki": kayip_farki,
    "en_buyuk_agirlik_farki": agirlik_farki,
    "sabit_terim_farki": sabit_farki,
    "en_buyuk_olasilik_farki": olasilik_farki,
    "referans_gradyan_normu": referans_gradyan_normu,
    "referans_iterasyon_sayisi": int(referans.n_iter_[0]),
    "kayip_farki_toleransi": 1e-8,
    "olasilik_farki_toleransi": 1e-4,
    "referans_gradyan_toleransi": 1e-6,
    "kontrol_gecti": kontrol_gecti
}

hedef = (
    CIKTI_KLASORU
    / f"referans_kontrol_1_{NEGATIF_KATSAYISI}_k{BILESEN_SAYISI}.json"
)

with open(hedef, "w", encoding="utf-8") as f:
    json.dump(rapor, f, ensure_ascii=False, indent=2)


print("\nBizim modelin kaybı:", bizim_kayip)
print("Referans modelin kaybı:", referans_kayip)
print("Mutlak kayıp farkı:", kayip_farki)
print("En büyük ağırlık farkı:", agirlik_farki)
print("Sabit terim farkı:", sabit_farki)
print("En büyük olasılık farkı:", olasilik_farki)
print("Referans gradyan normu:", referans_gradyan_normu)
print("Rapor kaydedildi:", hedef)

assert kontrol_gecti, (
    "Karşılaştırma toleransları sağlanmadı. "
    "Çıktıları incelememiz gerekiyor."
)

print("\nREFERANS KONTROLÜ GEÇTİ.")