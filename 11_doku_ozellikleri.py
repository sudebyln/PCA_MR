"""Ayni yamalarla kontrollu doku ozelligi deneyi; test verisi kullanilmaz.

Calistir: python 11_doku_ozellikleri.py
Gereken: 09_dogrulama.py, 10_ayar_taramasi.py, veri_hazir/, ciktilar/.
A: ham 49 ozellik, PCA49 (10. deneyin kontrol modeli).
B: ham49 -> egitimden ozellik standardizasyonu -> PCA49.
C: ham49 + std + aralik + normalize merkez kontrasti -> standardizasyon -> PCA52.
D: C ile ayni 52 giris ozelligi, PCA20 ile boyut azaltma.
Her kosulda 1:1, 1:2, 1:3; L2=0.001 sabit; ayni merkezler ve etiketler.
Esikler 0.05..0.95. A ve C tam bilesenli kontrol kosullaridir.
Bu, temel 49 yogunluk ozellikli yontemden AYRI bir ek deneydir.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from numpy.lib.stride_tricks import sliding_window_view


EPSILON = 0.001  # [0,1] yogunluk olceginde sabit; testten ogrenilmez.
L2 = 0.001
ORANLAR = (1, 2, 3)
ESIKLER = np.round(np.arange(1, 20) / 20, 2)
KOSULLAR = (
    ("A_ham49", "Ham49 / PCA49", "raw49", False, 49),
    ("B_olcekli49", "Olcekli49 / PCA49", "raw49", True, 49),
    ("C_doku52", "Doku52 / PCA52", "texture52", True, 52),
    ("D_doku20", "Doku52 / PCA20", "texture52", True, 20),
)


def doku_ozellikleri(X):
    """Yalnizca 7x7 GORUNTU yamasini kullanir; maske almaz.

    X: (N,49), satir sirali ham yogunluklar. Cikti: (N,52).
    std: populasyon std (ddof=0); kontrast: (merkez-ortalama)/(std+eps).
    """
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 2 and X.shape[1] == 49
    mu = X.mean(axis=1)
    std = X.std(axis=1, ddof=0)
    aralik = X.max(axis=1) - X.min(axis=1)
    kontrast = (X[:, 24] - mu) / (std + EPSILON)
    F = np.column_stack([X, std, aralik, kontrast])
    assert np.isfinite(F).all()
    return F


def modul_yukle(ad, yol):
    if not yol.is_file():
        raise FileNotFoundError(f"Gereken dosya ayni klasorde olmali: {yol.name}")
    spec = importlib.util.spec_from_file_location(ad, yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def kernel_uret(m):
    v = m["w"] / m["z_olcek"]
    q0 = m["pca_bilesenler"] @ v
    q = q0 / m["ozellik_olcek"]
    sabit = float(m["b"] - m["pca_ortalama"] @ q0
                  - m["z_ortalama"] @ v - m["ozellik_ortalama"] @ q)
    if len(q) == 49:
        q = np.r_[q, np.zeros(3)]
    return q, sabit


def calistir(args):
    baslangic = time.perf_counter()
    proje = Path(__file__).resolve().parent
    ortak = modul_yukle("ortak09", proje / "09_dogrulama.py")
    egitim = modul_yukle("egitim10", proje / "10_ayar_taramasi.py")
    veri = Path(args.veri) if args.veri else proje / "veri_hazir"
    onceki = Path(args.ornekler) if args.ornekler else proje / "ciktilar"
    cikti = Path(args.cikti) if args.cikti else onceki / "11_doku_ozellikleri"
    cikti.mkdir(parents=True, exist_ok=True)
    train = ortak.csv_oku(veri / "ids_train.csv")
    val = ortak.csv_oku(veri / "ids_val.csv")
    hastalar, hasta_idx = np.unique([r["hasta"] for r in val], return_inverse=True)
    assert {r["hasta"] for r in train}.isdisjoint(set(hastalar))
    X_val = np.load(veri / "X_val.npy", mmap_mode="r")
    y_val = np.load(veri / "y_val.npy", mmap_mode="r")
    assert X_val.shape == y_val.shape and X_val.shape[1:] == (256, 256)
    assert len(val) == len(X_val)
    assert [int(r["sira"]) for r in val] == list(range(len(val)))

    # Basit bir ozellik kontrolu: sabit yamada std/aralik/kontrast sifirdir.
    sabit_test = doku_ozellikleri(np.full((2, 49), 0.5))
    assert np.array_equal(sabit_test[:, :49], np.full((2, 49), 0.5))
    assert np.array_equal(sabit_test[:, 49:], np.zeros((2, 3)))

    modeller, kayitlar = [], []
    sayac = 0
    for oran in ORANLAR:
        kaynak = onceki / f"egitim_yamalari_1_{oran}.npz"
        sha = hashlib.sha256(kaynak.read_bytes()).hexdigest()
        with np.load(kaynak) as d:
            X = d["X"].astype(np.float64)
            y = d["y"].astype(np.float64)
            assert int(d["negatif_katsayisi"]) == oran
        assert X.shape == (len(y), 49) and np.isfinite(X).all()
        assert np.isin(y, [0, 1]).all()

        for ad, etiket, tur, olcekle, k in KOSULLAR:
            sayac += 1
            print(f"Model {sayac}/12: {ad}, 1:{oran}, k={k}, L2={L2}", flush=True)
            dosya_adi = f"{ad}_1_{oran}_k{k}.npz"
            ek = {}
            if ad == "A_ham49":
                yol = onceki / "10_ayar_taramasi" / f"model_1_{oran}_k49_l2_0p001.npz"
                if not yol.is_file():
                    raise FileNotFoundError(f"Once 10_ayar_taramasi.py calismali. Eksik: {yol}")
                with np.load(yol) as d:
                    assert bool(d["yakinsadi"]) and bool(d["referans_kontrol_gecti"])
                    assert np.isclose(float(d["l2"]), L2)
                    assert int(d["bilesen_sayisi"]) == 49
                    assert int(d["negatif_katsayisi"]) == oran
                    assert str(d["egitim_dosyasi_sha256"]) == sha
                    m = {key: d[key] for key in ("w", "b", "pca_ortalama", "pca_bilesenler", "z_ortalama", "z_olcek")}
                    norm = float(d["son_gradyan_normu"])
                    adim = int(d["adim"])
                    gecmis = d["kayip_gecmisi"]
                m["ozellik_ortalama"] = np.zeros(49)
                m["ozellik_olcek"] = np.ones(49)
                uygun = True
                ek = {"kaynak": str(yol.name), "kontrol": "10_deneyinde_gecmis"}
            else:
                F = X if tur == "raw49" else doku_ozellikleri(X)
                fm = F.mean(axis=0)
                fs = F.std(axis=0)
                fs = np.where(fs > 1e-8, fs, 1.0)
                Fs = (F - fm) / fs
                mu = Fs.mean(axis=0)
                Fc = Fs - mu
                vals, W = np.linalg.eigh(Fc.T @ Fc / (len(Fc) - 1))
                sira = np.argsort(vals)[::-1]
                vals, W = vals[sira], W[:, sira[:k]]
                ref_pca = PCA(n_components=k, svd_solver="full").fit(Fs)
                assert np.allclose(vals[:k], ref_pca.explained_variance_, atol=1e-10, rtol=1e-6)
                Wr = ref_pca.components_.T
                pca_hata = float(np.max(np.abs(W @ W.T - Wr @ Wr.T)))
                assert pca_hata < 1e-7
                Z = (Fc @ W).astype(np.float32).astype(np.float64)
                mz, sd = Z.mean(axis=0), Z.std(axis=0)
                sd = np.where(sd > 1e-8, sd, 1.0)
                A = np.ascontiguousarray((Z - mz) / sd)
                hata = egitim.gradyan_kontrol(A, y, L2)
                w, b, gecmis, adim, norm = egitim.egit(A, y, L2)
                ref = egitim.referans_kontrol(A, y, w, b, L2)
                uygun = bool(norm < egitim.GRAD_TOL and ref["kontrol_gecti"])
                m = {"w": w, "b": np.array(b), "pca_ortalama": mu,
                     "pca_bilesenler": W, "z_ortalama": mz, "z_olcek": sd,
                     "ozellik_ortalama": fm, "ozellik_olcek": fs}
                ek = {"gradyan_kontrol_hatasi": hata, "referans": ref,
                      "pca_referans_alt_uzay_hatasi": pca_hata}

            meta = {"kosul": ad, "etiket": etiket, "oran": oran, "k": k,
                    "l2": L2, "ozellik_turu": tur, "ozellik_standardizasyonu": olcekle,
                    "egitim_ornek_sayisi": len(y), "egitim_sha256": sha,
                    "model_dosyasi": dosya_adi, "adim": adim,
                    "son_kayip": float(gecmis[-1]), "son_gradyan_normu": norm,
                    "kontroller_gecti": uygun, **ek}
            kayitlar.append(meta)
            np.savez_compressed(cikti / dosya_adi, **m,
                ozellik_turu=tur, ozellik_standardizasyonu=olcekle,
                epsilon=EPSILON, l2=L2, negatif_katsayisi=oran, bilesen_sayisi=k,
                yakinsadi=norm < egitim.GRAD_TOL, kontroller_gecti=uygun,
                kayip_gecmisi=np.array(gecmis), egitim_sha256=sha)
            print(f"  adim={adim}, kayip={gecmis[-1]:.6f}, kontroller={uygun}", flush=True)
            if uygun:
                q, c = kernel_uret(m)
                modeller.append({"meta": meta, "param": m, "q": q, "c": c})
        del X

    with open(cikti / "egitim_kaydi.json", "w", encoding="utf-8") as f:
        json.dump(kayitlar, f, ensure_ascii=False, indent=2)
    if not modeller:
        raise RuntimeError("Kontrolleri gecen model yok.")
    kernel = np.column_stack([m["q"] for m in modeller])
    sabit = np.array([m["c"] for m in modeller])
    nm, nh, nt = len(modeller), len(hastalar), len(ESIKLER)
    TP = np.zeros((nm, nh, nt), dtype=np.int64)
    FP, FN = np.zeros_like(TP), np.zeros_like(TP)
    bos_fp = np.zeros((nm, nt), dtype=np.int64)
    kacirilan = np.zeros_like(bos_fp)
    yuk = np.zeros(nh, dtype=np.int64)
    max_skor_hatasi = 0.0
    sayim_kontrol = False
    print(f"\n{nm} model, {nh} hasta, {len(X_val)} TAM dogrulama kesiti.", flush=True)

    for i in range(len(X_val)):
        img, mask = X_val[i], y_val[i]
        assert np.isfinite(img).all() and np.isin(mask, [0, 1]).all()
        gt = mask.reshape(-1).astype(bool)
        npos, h = int(gt.sum()), hasta_idx[i]
        assert npos == int(val[i]["tumor_piksel"])
        yuk[h] += npos
        windows = sliding_window_view(np.pad(img, 3, mode="reflect"), (7, 7))
        probs = np.empty((nm, 256 * 256), dtype=np.float64)
        for bas in range(0, 256 * 256, 4096):
            son = min(bas + 4096, 256 * 256)
            r, c = np.divmod(np.arange(bas, son), 256)
            Xb = windows[r, c].reshape(-1, 49).astype(np.float64)
            F = doku_ozellikleri(Xb)
            skor = F @ kernel + sabit
            if i == 0 and bas == 0:
                for j, m in enumerate(modeller):
                    p = m["param"]
                    f = Xb if m["meta"]["ozellik_turu"] == "raw49" else F
                    fs = (f - p["ozellik_ortalama"]) / p["ozellik_olcek"]
                    z = (fs - p["pca_ortalama"]) @ p["pca_bilesenler"]
                    direkt = ((z - p["z_ortalama"]) / p["z_olcek"]) @ p["w"] + float(p["b"])
                    hata = float(np.max(np.abs(direkt - skor[:, j])))
                    max_skor_hatasi = max(max_skor_hatasi, hata)
                    assert np.allclose(direkt, skor[:, j], atol=1e-10, rtol=1e-10)
            probs[:, bas:son] = np.exp(-np.logaddexp(0.0, -skor)).T
        assert np.isfinite(probs).all()
        for j in range(nm):
            tp, fp = ortak.esik_sayimlari(probs[j], gt, ESIKLER)
            if npos > 0 and not sayim_kontrol:
                for t, esik in enumerate(ESIKLER):
                    pr = probs[j] >= esik
                    assert tp[t] == np.logical_and(gt, pr).sum()
                    assert fp[t] == np.logical_and(~gt, pr).sum()
            TP[j,h] += tp
            FP[j,h] += fp
            FN[j,h] += npos - tp
            if npos == 0:
                bos_fp[j] += fp
            else:
                kacirilan[j] += (tp + fp == 0)
        if npos > 0:
            sayim_kontrol = True
        if (i+1) % 25 == 0 or i+1 == len(X_val):
            print(f"Islenen kesit: {i+1}/{len(X_val)}", flush=True)

    assert np.array_equal(TP + FN, np.broadcast_to(yuk[None,:,None], TP.shape))
    pozitif = yuk > 0
    assert pozitif.any()
    dice, iou, duy = ortak.metrikler(TP, FP, FN)
    ortalama = dice[:,pozitif,:].mean(axis=1)
    satirlar, en_iyiler = [], []
    for j, m in enumerate(modeller):
        meta = m["meta"]
        t = int(np.argmax(ortalama[j]))
        en_iyiler.append({**meta, "esik": float(ESIKLER[t]),
                         "ortalama_hasta_dice": float(ortalama[j,t])})
        for t, esik in enumerate(ESIKLER):
            satirlar.append([meta["kosul"], f"1:{meta['oran']}", meta["k"], L2,
                float(esik), float(ortalama[j,t]), float(np.median(dice[j,pozitif,t])),
                float(iou[j,pozitif,t].mean()), float(duy[j,pozitif,t].mean()),
                int(bos_fp[j,t]), int(kacirilan[j,t]), meta["model_dosyasi"]])
    ortak.csv_yaz(cikti / "doku_dogrulama_karsilastirmasi.csv", [
        "kosul", "oran", "k", "l2", "esik", "ortalama_hasta_dice", "medyan_hasta_dice",
        "ortalama_hasta_iou", "ortalama_hasta_duyarlilik", "bos_kesit_fp_piksel",
        "kacirilan_tumorlu_kesit", "model_dosyasi"], satirlar)
    np.savez_compressed(cikti / "hasta_sayimlari.npz", TP=TP, FP=FP, FN=FN,
        hasta=hastalar, referans_piksel=yuk, esikler=ESIKLER,
        model_dosyalari=np.array([m["meta"]["model_dosyasi"] for m in modeller]))
    j, t = np.unravel_index(np.argmax(ortalama), ortalama.shape)
    secili = {**modeller[j]["meta"], "esik": float(ESIKLER[t]),
              "ortalama_hasta_dice": float(ortalama[j,t])}
    hasta_satirlari = [[hasta, int(yuk[h]), int(TP[j,h,t]), int(FP[j,h,t]), int(FN[j,h,t]),
                       float(dice[j,h,t]), float(iou[j,h,t]), float(duy[j,h,t])]
                       for h,hasta in enumerate(hastalar)]
    ortak.csv_yaz(cikti / "secili_model_hasta_sonuclari.csv", [
        "hasta", "referans_piksel", "tp", "fp", "fn", "dice", "iou", "duyarlilik"], hasta_satirlari)
    rapor = {"durum": "ayri_doku_ozelligi_deneyi_dogrulama_secimi_test_sonucu_degil",
        "secili_model": secili, "model_bazinda_en_iyiler": en_iyiler,
        "ozellik_tanimi": {"ham_yogunluk": 49, "std": "ddof=0",
            "aralik": "max-min", "normalize_merkez_kontrasti": "(x24-mean)/(std+0.001)",
            "epsilon": EPSILON},
        "ornek_merkezleri_degisti": False, "l2": L2,
        "val_hasta_sayisi": nh, "val_kesit_sayisi": len(X_val),
        "pozitif_referansli_hasta_sayisi": int(pozitif.sum()),
        "olcut": "pozitif_referansli_hastalarda_ortalama_hasta_dice",
        "hasta_puani": "hastanin_tum_kesitlerinde_TP_FP_FN_toplanir",
        "esik_adaylari": ESIKLER.tolist(), "test_verisi_kullanildi": False,
        "denenen_model_sayisi": 12, "uygun_model_sayisi": nm,
        "birlestirme_en_buyuk_skor_hatasi": max_skor_hatasi,
        "hizli_esik_sayimi_dogrulandi": sayim_kontrol,
        "sklearn_surumu": sklearn.__version__, "numpy_surumu": np.__version__,
        "sure_saniye": time.perf_counter() - baslangic}
    with open(cikti / "doku_deneyi_sonucu.json", "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print("\nHER KOSULUN EN IYI AYARI:")
    for ad, _, _, _, _ in KOSULLAR:
        adaylar = [e for e in en_iyiler if e["kosul"] == ad]
        if adaylar:
            en = max(adaylar, key=lambda e:e["ortalama_hasta_dice"])
            print(f"{ad}: 1:{en['oran']}, k={en['k']}, esik={en['esik']:.2f}, Dice={en['ortalama_hasta_dice']:.4f}")
    print(f"\nSECILEN: {secili['kosul']}, 1:{secili['oran']}, k={secili['k']}, esik={secili['esik']:.2f}")
    print(f"Ortalama hasta Dice: {secili['ortalama_hasta_dice']:.4f}")
    print(f"Gecerli model: {nm}/12 | sure: {rapor['sure_saniye']:.1f} saniye")
    print("Sonuclar dogrulama sonuclaridir. Test verisi acilmadi.")
    print("Ciktilar:", cikti.resolve())

    fig, ax = plt.subplots(figsize=(10,5))
    x = np.arange(len(KOSULLAR))
    genislik = 0.24
    for r, oran in enumerate(ORANLAR):
        degerler = []
        for ad, *_ in KOSULLAR:
            aday = [e for e in en_iyiler if e["kosul"]==ad and e["oran"]==oran]
            degerler.append(aday[0]["ortalama_hasta_dice"] if aday else np.nan)
        bars = ax.bar(x+(r-1)*genislik, degerler, width=genislik, label=f"1:{oran}")
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xticks(x, labels=[k[1] for k in KOSULLAR])
    ax.set_ylabel("En iyi esikte ortalama hasta Dice")
    ax.set_title("Ayni egitim yamalariyla doku ozelligi karsilastirmasi")
    ax.set_ylim(0,1)
    ax.grid(axis="y", alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cikti / "doku_karsilastirmasi.png", dpi=180)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--veri")
    p.add_argument("--ornekler")
    p.add_argument("--cikti")
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        calistir(args)
