from pathlib import Path
import csv

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# 1. Klasörleri belirle.
PROJE_KLASORU = Path(__file__).resolve().parent
VERI_KLASORU = PROJE_KLASORU / "veri_hazir"
CIKTI_KLASORU = PROJE_KLASORU / "ciktilar"
CIKTI_KLASORU.mkdir(exist_ok=True)


# 2. Örnekleme ayarları.
NEGATIF_KATSAYISI = 3  # 1:1 için 1, 1:2 için 2, 1:3 için 3
HASTA_BASI_BUTCE = 1000
TOHUM = 42

rng = np.random.default_rng(TOHUM)


# 3. Yalnızca eğitim verisini yükle.
goruntuler = np.load(
    VERI_KLASORU / "X_train.npy", mmap_mode="r"
)
maskeler = np.load(
    VERI_KLASORU / "y_train.npy", mmap_mode="r"
)

# Her kesitin hangi hastaya ait olduğunu oku.
with open(
    VERI_KLASORU / "ids_train.csv",
    encoding="utf-8-sig",
    newline=""
) as f:
    kayitlar = list(csv.DictReader(f))


# 4. Dosyaların boyutlarını ve satır sırasını kontrol et.
assert goruntuler.shape == maskeler.shape
assert goruntuler.shape[1:] == (256, 256)
assert len(kayitlar) == len(goruntuler)
assert [int(k["sira"]) for k in kayitlar] == list(range(len(kayitlar)))
assert NEGATIF_KATSAYISI in (1, 2, 3)

hasta_kimlikleri = np.array([k["hasta"] for k in kayitlar])
hastalar = np.unique(hasta_kimlikleri)

X_parcalari = []
y_parcalari = []
konum_parcalari = []
ozet = []


# 5. Hastaları tek tek işle.
for hasta_no, hasta in enumerate(hastalar, start=1):

    # Hastanın bütün eğitim kesitlerini birlikte ele al.
    kesitler = np.flatnonzero(hasta_kimlikleri == hasta)
    hasta_maskeleri = maskeler[kesitler].reshape(-1)

    pozitifler = np.flatnonzero(hasta_maskeleri == 1)
    negatifler = np.flatnonzero(hasta_maskeleri == 0)

    assert len(pozitifler) + len(negatifler) == hasta_maskeleri.size

    # Tamamen boş referanslı hastadan yalnızca negatif örnek al.
    if len(pozitifler) == 0:
        n_pozitif = 0
        n_negatif = min(HASTA_BASI_BUTCE, len(negatifler))

    else:
        # Bütçeye ve mevcut piksel sayılarına uygun miktarı bul.
        # Bir sınıfta örnek azsa oranı koruyarak toplamı azalt.
        n_pozitif = min(
            HASTA_BASI_BUTCE // (1 + NEGATIF_KATSAYISI),
            len(pozitifler),
            len(negatifler) // NEGATIF_KATSAYISI
        )
        n_negatif = n_pozitif * NEGATIF_KATSAYISI

    # Aynı merkez pikseli tekrar seçmeden rastgele örnekle.
    secilen = np.concatenate([
        rng.choice(pozitifler, size=n_pozitif, replace=False),
        rng.choice(negatifler, size=n_negatif, replace=False)
    ])

    # Seçilen konumları kesit, satır ve sütun bilgisine dönüştür.
    yerel_kesit, satir, sutun = np.unravel_index(
        secilen, (len(kesitler), 256, 256)
    )
    genel_kesit = kesitler[yerel_kesit]

    # Seçilen merkezlerin 7×7 yamalarını çıkar.
    for kesit in np.unique(genel_kesit):
        secim = genel_kesit == kesit
        r = satir[secim]
        c = sutun[secim]

        dolgulu = np.pad(goruntuler[kesit], 3, mode="reflect")
        pencereler = sliding_window_view(dolgulu, (7, 7))

        yamalar = pencereler[r, c].reshape(-1, 49)
        etiketler = maskeler[kesit, r, c]

        # Her örneğin nereden geldiğini de sakla.
        konumlar = np.column_stack([
            np.full(len(r), kesit), r, c
        ])

        X_parcalari.append(yamalar.astype(np.float32))
        y_parcalari.append(etiketler.astype(np.uint8))
        konum_parcalari.append(konumlar.astype(np.int32))

    ozet.append([
        hasta, n_pozitif, n_negatif, n_pozitif + n_negatif
    ])

    print(
        f"Hasta {hasta_no}/{len(hastalar)}: "
        f"+{n_pozitif}, -{n_negatif}"
    )


# 6. Bütün hastaların örneklerini tek matriste birleştir.
X = np.concatenate(X_parcalari)
y = np.concatenate(y_parcalari)
konumlar = np.concatenate(konum_parcalari)


# 7. Örneklerin doğru oluşturulduğunu kontrol et.
assert X.shape == (len(y), 49)
assert np.isfinite(X).all()

# Aynı merkez piksel iki kez seçilmiş olmamalı.
assert len(np.unique(konumlar, axis=0)) == len(y)

# Vektörün 24. indisi orijinal merkez yoğunluğuyla aynı olmalı.
assert np.array_equal(
    X[:, 24], goruntuler[tuple(konumlar.T)]
)

# Her etiket, kendi merkezinin gerçek maskesinden gelmeli.
assert np.array_equal(
    y, maskeler[tuple(konumlar.T)]
)


# 8. Özellikleri, etiketleri ve ayarları kaydet.
ad = f"egitim_yamalari_1_{NEGATIF_KATSAYISI}"

np.savez_compressed(
    CIKTI_KLASORU / f"{ad}.npz",
    X=X,
    y=y,
    konumlar=konumlar,
    tohum=TOHUM,
    negatif_katsayisi=NEGATIF_KATSAYISI,
    hasta_basi_butce=HASTA_BASI_BUTCE
)

# Hasta başına örnek sayılarını tablo olarak kaydet.
with open(
    CIKTI_KLASORU / f"{ad}_ozet.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    yazici = csv.writer(f)
    yazici.writerow(["hasta", "pozitif", "negatif", "toplam"])
    yazici.writerows(ozet)


print("\nX boyutu:", X.shape)
print("y boyutu:", y.shape)
print("Pozitif yama:", int((y == 1).sum()))
print("Negatif yama:", int((y == 0).sum()))
print("Kaydedildi:", CIKTI_KLASORU / f"{ad}.npz")