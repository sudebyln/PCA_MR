"""Uc baslangic modelini TAM dogrulama kesitlerinde karsilastirir.

VS Code terminali: python 09_dogrulama.py
Model ayarlari: k=10, kaydedilmis L2; oranlar 1:1 / 1:2 / 1:3.
Esikler: 0.05, 0.10, ..., 0.95. Test dosyalari acilmaz.
Secilen ayar bu adaylar arasindaki baslangic secimidir; nihai model degildir.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time

import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view


def csv_oku(yol):
    with open(yol, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_yaz(yol, baslik, satirlar):
    with open(yol, "w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.writer(f)
        yazici.writerow(baslik)
        yazici.writerows(satirlar)


def esik_sayimlari(p, gt, esikler):
    """Her esikte TP/FP; p >= esik kuralini tam korur.

    searchsorted(..., side='right'): bir skor kac esige esit/buyuk?
    Kova sayimlarindan her esigi gecen piksel sayilari elde edilir.
    Boylece 19 ayri maske olusturmadan butun pikselleri sayariz.
    """
    sonuc = []
    for sinif in (gt, ~gt):
        kovalar = np.searchsorted(esikler, p[sinif], side="right")
        sayim = np.bincount(kovalar, minlength=len(esikler) + 1)
        gecen = int(sinif.sum()) - np.cumsum(sayim)[:-1]
        sonuc.append(gecen)
    return sonuc[0], sonuc[1]


def metrikler(tp, fp, fn):
    payda_dice = 2 * tp + fp + fn
    payda_iou = tp + fp + fn
    payda_duyarlilik = tp + fn
    dice = np.divide(2 * tp, payda_dice,
                     out=np.ones(tp.shape, dtype=float), where=payda_dice != 0)
    iou = np.divide(tp, payda_iou,
                    out=np.ones(tp.shape, dtype=float), where=payda_iou != 0)
    duyarlilik = np.divide(tp, payda_duyarlilik,
                           out=np.full(tp.shape, np.nan), where=payda_duyarlilik != 0)
    return dice, iou, duyarlilik


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--veri", help="veri_hazir klasoru")
    parser.add_argument("--modeller", help="lojistik modellerinin klasoru")
    parser.add_argument("--cikti", help="sonuclarin kaydedilecegi klasor")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    proje = Path(__file__).resolve().parent
    veri = Path(args.veri) if args.veri else proje / "veri_hazir"
    modeller_yolu = Path(args.modeller) if args.modeller else proje / "ciktilar"
    cikti = Path(args.cikti) if args.cikti else proje / "ciktilar"
    cikti.mkdir(parents=True, exist_ok=True)

    oranlar = (1, 2, 3)
    k = 10
    esikler = np.round(np.arange(1, 20) / 20, 2)
    batch = 8192
    baslangic = time.perf_counter()

    # Once uc modelin de mevcut oldugunu denetle.
    modeller = []
    model_kayitlari = []
    for oran in oranlar:
        yol = modeller_yolu / f"lojistik_1_{oran}_k{k}.npz"
        if not yol.is_file():
            raise FileNotFoundError(f"Eksik model: {yol}")
        with np.load(yol) as dosya:
            m = {anahtar: dosya[anahtar] for anahtar in (
                "w", "b", "pca_ortalama", "pca_bilesenler",
                "z_ortalama", "z_olcek", "l2", "negatif_katsayisi",
                "bilesen_sayisi", "yakinsadi"
            )}
        assert int(m["negatif_katsayisi"]) == oran
        assert int(m["bilesen_sayisi"]) == k
        assert m["w"].shape == (k,) and m["pca_bilesenler"].shape == (49, k)
        assert np.all(m["z_olcek"] > 0)
        assert bool(m["yakinsadi"]), f"1:{oran} modeli yakinsamamis."
        modeller.append(m)
        model_kayitlari.append({
            "oran": oran, "dosya": yol.name, "l2": float(m["l2"]),
            "sha256": hashlib.sha256(yol.read_bytes()).hexdigest()
        })
    assert all(np.isclose(float(m["l2"]), 0.01) for m in modeller)

    # Bu uc dogrusal donusumu birlestirmek ayni skoru daha hizli verir:
    # Z=(X-mu)W; A=(Z-mz)/sd; skor=A w+b = X q+c.
    kerneller, sabitler = [], []
    for m in modeller:
        v = m["w"] / m["z_olcek"]
        q = m["pca_bilesenler"] @ v
        c = float(m["b"] - m["pca_ortalama"] @ q - m["z_ortalama"] @ v)
        kerneller.append(q)
        sabitler.append(c)
    kernel = np.column_stack(kerneller)  # 49 x 3
    sabit = np.array(sabitler)

    train_kayitlari = csv_oku(veri / "ids_train.csv")
    val_kayitlari = csv_oku(veri / "ids_val.csv")
    train_hastalar = {r["hasta"] for r in train_kayitlari}
    hastalar, hasta_indeksleri = np.unique(
        [r["hasta"] for r in val_kayitlari], return_inverse=True
    )
    assert train_hastalar.isdisjoint(set(hastalar))

    X_val = np.load(veri / "X_val.npy", mmap_mode="r")
    y_val = np.load(veri / "y_val.npy", mmap_mode="r")
    assert X_val.shape == y_val.shape and X_val.shape[1:] == (256, 256)
    assert len(X_val) == len(val_kayitlari)
    assert [int(r["sira"]) for r in val_kayitlari] == list(range(len(X_val)))

    boyut = (len(oranlar), len(hastalar), len(esikler))
    TP = np.zeros(boyut, dtype=np.int64)
    FP = np.zeros(boyut, dtype=np.int64)
    FN = np.zeros(boyut, dtype=np.int64)
    referans_pikseller = np.zeros(len(hastalar), dtype=np.int64)
    bos_kesit_fp = np.zeros((len(oranlar), len(esikler)), dtype=np.int64)
    kacirilan_kesit = np.zeros_like(bos_kesit_fp)
    pozitif_kesit_sayisi = 0
    birlestirme_hatasi = 0.0
    sayim_kontrolu_gecti = False

    print(f"Hasta ortusmesi YOK. {len(hastalar)} hasta, {len(X_val)} TAM kesit.", flush=True)
    print("Uc model ayni kesitlerde, 19 esikte degerlendiriliyor...", flush=True)
    for i in range(len(X_val)):
        goruntu = X_val[i]
        mask = y_val[i]
        assert np.isfinite(goruntu).all()
        assert np.isin(mask, [0, 1]).all()
        gt = mask.reshape(-1).astype(bool)
        n_pozitif = int(gt.sum())
        assert n_pozitif == int(val_kayitlari[i]["tumor_piksel"])
        hasta = hasta_indeksleri[i]
        referans_pikseller[hasta] += n_pozitif
        pozitif_kesit_sayisi += int(n_pozitif > 0)

        pencereler = sliding_window_view(np.pad(goruntu, 3, mode="reflect"), (7, 7))
        olasiliklar = np.empty((256 * 256, 3), dtype=np.float64)
        for bas in range(0, 256 * 256, batch):
            son = min(bas + batch, 256 * 256)
            r, c = np.divmod(np.arange(bas, son), 256)
            X = pencereler[r, c].reshape(-1, 49).astype(np.float64)
            skorlar = X @ kernel + sabit
            if i == 0 and bas == 0:
                for j, m in enumerate(modeller):
                    Z = (X - m["pca_ortalama"]) @ m["pca_bilesenler"]
                    A = (Z - m["z_ortalama"]) / m["z_olcek"]
                    dogrudan = A @ m["w"] + float(m["b"])
                    hata = float(np.max(np.abs(skorlar[:, j] - dogrudan)))
                    birlestirme_hatasi = max(birlestirme_hatasi, hata)
                    assert np.allclose(skorlar[:, j], dogrudan, atol=1e-10, rtol=1e-10)
            olasiliklar[bas:son] = np.exp(-np.logaddexp(0.0, -skorlar))
        assert np.isfinite(olasiliklar).all()

        for j in range(len(oranlar)):
            tp, fp = esik_sayimlari(olasiliklar[:, j], gt, esikler)
            # Hizli esik sayimini ilk pozitif kesitte dogrudan maskelerle denetle.
            if n_pozitif > 0 and not sayim_kontrolu_gecti:
                for t, esik in enumerate(esikler):
                    pr = olasiliklar[:, j] >= esik
                    assert tp[t] == np.logical_and(gt, pr).sum()
                    assert fp[t] == np.logical_and(~gt, pr).sum()
            TP[j, hasta] += tp
            FP[j, hasta] += fp
            FN[j, hasta] += n_pozitif - tp
            if n_pozitif == 0:
                bos_kesit_fp[j] += fp
            else:
                kacirilan_kesit[j] += (tp + fp == 0)
        if n_pozitif > 0:
            sayim_kontrolu_gecti = True

        if (i + 1) % 25 == 0 or i + 1 == len(X_val):
            print(f"Islenen kesit: {i + 1}/{len(X_val)}", flush=True)

    pozitif_hastalar = referans_pikseller > 0
    assert pozitif_hastalar.any()
    assert np.array_equal(TP + FN, np.broadcast_to(referans_pikseller[None, :, None], boyut))
    dice, iou, duyarlilik = metrikler(TP, FP, FN)
    ortalama_dice = dice[:, pozitif_hastalar, :].mean(axis=1)

    # Her hasta once kendi kesitlerindeki TP/FP/FN toplamlariyla puanlanir.
    # Ardindan pozitif referansli hastalar esit agirlikla ortalanir.
    hasta_satirlari, esik_satirlari = [], []
    for j, oran in enumerate(oranlar):
        for t, esik in enumerate(esikler):
            esik_satirlari.append([
                f"1:{oran}", float(esik), int(pozitif_hastalar.sum()),
                float(ortalama_dice[j, t]),
                float(np.median(dice[j, pozitif_hastalar, t])),
                float(iou[j, pozitif_hastalar, t].mean()),
                float(duyarlilik[j, pozitif_hastalar, t].mean()),
                int(bos_kesit_fp[j, t]), int(kacirilan_kesit[j, t])
            ])
            for h, hasta in enumerate(hastalar):
                hasta_satirlari.append([
                    f"1:{oran}", float(esik), hasta,
                    int(referans_pikseller[h]), int(TP[j, h, t]),
                    int(FP[j, h, t]), int(FN[j, h, t]),
                    float(dice[j, h, t]), float(iou[j, h, t]),
                    float(duyarlilik[j, h, t])
                ])
    csv_yaz(cikti / "val_esik_karsilastirma_k10.csv", [
        "oran", "esik", "pozitif_hasta_sayisi", "ortalama_hasta_dice",
        "medyan_hasta_dice", "ortalama_hasta_iou", "ortalama_hasta_duyarlilik",
        "bos_kesitlerde_fp_piksel", "kacirilan_tumorlu_kesit"
    ], esik_satirlari)
    csv_yaz(cikti / "val_hasta_sonuclari_k10.csv", [
        "oran", "esik", "hasta", "referans_piksel", "tp", "fp", "fn",
        "dice", "iou", "duyarlilik"
    ], hasta_satirlari)

    print("\nHER ORANIN BU IZGARADAKI EN IYI ESIGI:")
    en_iyiler = []
    for j, oran in enumerate(oranlar):
        t = int(np.argmax(ortalama_dice[j]))
        sonuc = {"negatif_katsayisi": oran, "esik": float(esikler[t]),
                 "ortalama_hasta_dice": float(ortalama_dice[j, t])}
        en_iyiler.append(sonuc)
        print(f"1:{oran} | esik={esikler[t]:.2f} | ortalama hasta Dice={ortalama_dice[j, t]:.4f}")

    # Esit puanda sirasi once gelen: dusuk oran, sonra dusuk esik.
    j, t = np.unravel_index(np.argmax(ortalama_dice), ortalama_dice.shape)
    secim = {
        "durum": "k10_l2_0.01_baslangic_karsilastirmasi_nihai_degil",
        "negatif_katsayisi": oranlar[j], "bilesen_sayisi": k,
        "l2": float(modeller[j]["l2"]), "esik": float(esikler[t]),
        "model_dosyasi": model_kayitlari[j]["dosya"],
        "ortalama_hasta_dice": float(ortalama_dice[j, t]),
        "olcut": "pozitif_referansli_hastalarin_ortalama_hasta_dice_degeri",
        "hasta_puani": "hastanin_tum_kesitlerinde_TP_FP_FN_toplanir",
        "val_kesit_sayisi": len(X_val), "val_hasta_sayisi": len(hastalar),
        "pozitif_val_hasta_sayisi": int(pozitif_hastalar.sum()),
        "pozitif_val_kesit_sayisi": pozitif_kesit_sayisi,
        "aday_esikler": esikler.tolist(), "oran_bazinda_en_iyiler": en_iyiler,
        "modeller": model_kayitlari,
        "birlestirme_en_buyuk_skor_hatasi": birlestirme_hatasi,
        "hizli_esik_sayimi_dogrulandi": sayim_kontrolu_gecti,
        "esitlik_kurali": "en_dusuk_oran_sonra_en_dusuk_esik",
        "numpy_surumu": np.__version__,
        "sure_saniye": time.perf_counter() - baslangic,
        "test_verisi_kullanildi": False
    }
    with open(cikti / "secili_dogrulama_ayari_k10.json", "w", encoding="utf-8") as f:
        json.dump(secim, f, ensure_ascii=False, indent=2)
    print(f"\nBASLANGIC SECIMI: 1:{oranlar[j]}, esik {esikler[t]:.2f}, Dice {ortalama_dice[j,t]:.4f}")
    print("Bu sonuclar model secimi icin dogrulama sonuclaridir; test sonucu degildir.")
    print(f"Toplam sure: {secim['sure_saniye']:.1f} saniye")
    print("Ciktilar:", cikti.resolve())

    plt.figure(figsize=(9, 5))
    for j, oran in enumerate(oranlar):
        plt.plot(esikler, ortalama_dice[j], marker="o", label=f"1:{oran}")
    plt.xlabel("Karar esigi")
    plt.ylabel("Pozitif referansli hastalarda ortalama hasta Dice")
    plt.title("Tam dogrulama karsilastirmasi - k=10, L2=0.01")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(cikti / "val_esik_dice_k10.png", dpi=180)
    if args.no_show:
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    main()
