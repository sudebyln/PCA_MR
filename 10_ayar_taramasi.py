"""PCA ve lojistik regresyon icin kontrollu baslangic ayar taramasi.

Calistir: python 10_ayar_taramasi.py
Gereken: 09_dogrulama.py, veri_hazir/, ciktilar/egitim_yamalari_1_*.npz
Adaylar: oranlar 1:1,1:2,1:3; k=5,10,20,49; L2=0.001,0.01,0.1.
36 model, her model icin 0.05..0.95 arasinda 19 karar esigi.
PCA ve standartlastirma sadece egitimden ogrenilir. Test dosyalari acilmaz.
Ana egitim kendi gradyan inisimizdir; sklearn yalnizca referans kontroludur.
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
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from numpy.lib.stride_tricks import sliding_window_view


ORANLAR = (1, 2, 3)
K_ADAYLARI = (5, 10, 20, 49)
L2_ADAYLARI = (0.001, 0.01, 0.1)
ESIKLER = np.round(np.arange(1, 20) / 20, 2)
OGRENME_ORANI = 1.0
MAX_ADIM = 5000
GRAD_TOL = 1e-6


def kayip_gradyan(A, y, w, b, l2):
    skor = A @ w + b
    p = np.exp(-np.logaddexp(0.0, -skor))
    kayip = float(np.mean(np.logaddexp(0.0, skor) - y * skor)
                  + l2 * np.dot(w, w) / 2)
    hata = p - y
    return kayip, A.T @ hata / len(y) + l2 * w, float(hata.mean())


def gradyan_kontrol(A, y, l2):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), size=min(256, len(y)), replace=False)
    a, yy = A[idx], y[idx]
    theta = rng.normal(0, 0.1, A.shape[1] + 1)
    _, dw, db = kayip_gradyan(a, yy, theta[:-1], theta[-1], l2)
    analitik = np.r_[dw, db]
    sayisal = np.empty_like(theta)
    eps = 1e-5
    for j in range(len(theta)):
        arti, eksi = theta.copy(), theta.copy()
        arti[j] += eps
        eksi[j] -= eps
        lp = kayip_gradyan(a, yy, arti[:-1], arti[-1], l2)[0]
        lm = kayip_gradyan(a, yy, eksi[:-1], eksi[-1], l2)[0]
        sayisal[j] = (lp - lm) / (2 * eps)
    hata = float(np.linalg.norm(analitik - sayisal) / max(
        1e-12, np.linalg.norm(analitik) + np.linalg.norm(sayisal)))
    assert hata < 1e-6, "Sonlu fark gradyan kontrolu gecmedi."
    return hata


def egit(A, y, l2):
    w, b = np.zeros(A.shape[1], dtype=np.float64), 0.0
    gecmis = []
    for adim in range(MAX_ADIM + 1):
        kayip, dw, db = kayip_gradyan(A, y, w, b, l2)
        norm = float(np.linalg.norm(np.r_[dw, db]))
        assert np.isfinite(kayip) and np.isfinite(norm)
        gecmis.append(kayip)
        if norm < GRAD_TOL or adim == MAX_ADIM:
            break
        w -= OGRENME_ORANI * dw
        b -= OGRENME_ORANI * db
    return w, b, gecmis, adim, norm


def referans_kontrol(A, y, w, b, l2):
    ref = LogisticRegression(C=1 / (len(y) * l2), solver="lbfgs",
                             fit_intercept=True, class_weight=None,
                             tol=1e-10, max_iter=3000)
    ref.fit(A, y)
    wr, br = ref.coef_[0], float(ref.intercept_[0])
    j, _, _ = kayip_gradyan(A, y, w, b, l2)
    jr, dw, db = kayip_gradyan(A, y, wr, br, l2)
    p = np.exp(-np.logaddexp(0.0, -(A @ w + b)))
    pr = ref.predict_proba(A)[:, 1]
    fark_j = abs(j - jr)
    fark_p = float(np.max(np.abs(p - pr)))
    norm = float(np.linalg.norm(np.r_[dw, db]))
    gecti = bool(fark_j < 1e-8 and fark_p < 1e-4 and norm < 1e-6)
    return {"kontrol_gecti": gecti, "kayip_farki": fark_j,
            "en_buyuk_olasilik_farki": fark_p, "referans_gradyan_normu": norm,
            "en_buyuk_agirlik_farki": float(np.max(np.abs(w - wr))),
            "sabit_farki": abs(b - br), "referans_iterasyon": int(ref.n_iter_[0])}


def ortak_modul(proje):
    yol = proje / "09_dogrulama.py"
    if not yol.is_file():
        raise FileNotFoundError("09_dogrulama.py bu dosyayla ayni klasorde olmali.")
    spec = importlib.util.spec_from_file_location("ortak_dogrulama", yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def calistir(args):
    baslangic = time.perf_counter()
    proje = Path(__file__).resolve().parent
    ortak = ortak_modul(proje)
    veri = Path(args.veri) if args.veri else proje / "veri_hazir"
    ornekler = Path(args.ornekler) if args.ornekler else proje / "ciktilar"
    cikti = Path(args.cikti) if args.cikti else proje / "ciktilar" / "10_ayar_taramasi"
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

    modeller, tum_egitim_kayitlari = [], []
    pca_kontrolleri = []
    model_sayisi = len(ORANLAR) * len(K_ADAYLARI) * len(L2_ADAYLARI)
    sayac = 0
    for oran in ORANLAR:
        yol = ornekler / f"egitim_yamalari_1_{oran}.npz"
        veri_sha = hashlib.sha256(yol.read_bytes()).hexdigest()
        with np.load(yol) as d:
            X = d["X"].astype(np.float64)
            y = d["y"].astype(np.float64)
            assert int(d["negatif_katsayisi"]) == oran
        assert X.shape == (len(y), 49) and np.isfinite(X).all()
        assert np.isin(y, [0, 1]).all()
        mu = X.mean(axis=0)
        Xc = X - mu
        ozdeger, W = np.linalg.eigh(Xc.T @ Xc / (len(Xc) - 1))
        sira = np.argsort(ozdeger)[::-1]
        ozdeger, W = ozdeger[sira], W[:, sira]

        # PCA'yi sklearn'un SVD tabanli PCA'siyla da karsilastir.
        pca_ref = PCA(n_components=49, svd_solver="full").fit(X)
        assert np.allclose(ozdeger, pca_ref.explained_variance_, atol=1e-10, rtol=1e-6)
        for k in K_ADAYLARI:
            Wk, Wr = W[:, :k], pca_ref.components_[:k].T
            fark = float(np.max(np.abs(Wk @ Wk.T - Wr @ Wr.T)))
            assert fark < 1e-7, "PCA referans alt uzay kontrolu gecmedi."
            pca_kontrolleri.append({"oran": oran, "k": k, "alt_uzay_farki": fark})
        del pca_ref

        # Onceki 04/06 dosyalari gibi PCA egitim skorlari float32 saklanir.
        Z_tam = (Xc @ W).astype(np.float32)
        for k in K_ADAYLARI:
            Z = Z_tam[:, :k].astype(np.float64)
            mz = Z.mean(axis=0)
            sd = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
            A = np.ascontiguousarray((Z - mz) / sd)
            for l2 in L2_ADAYLARI:
                sayac += 1
                print(f"Model {sayac}/{model_sayisi}: 1:{oran}, k={k}, L2={l2}", flush=True)
                hata_grad = gradyan_kontrol(A, y, l2)
                w, b, gecmis, adim, norm = egit(A, y, l2)
                ref = referans_kontrol(A, y, w, b, l2)
                uygun = bool(norm < GRAD_TOL and ref["kontrol_gecti"])
                dosya_adi = f"model_1_{oran}_k{k}_l2_{str(l2).replace('.', 'p')}.npz"
                m = {"oran": oran, "k": k, "l2": l2, "dosya": dosya_adi,
                     "adim": adim, "son_kayip": gecmis[-1], "gradyan_normu": norm,
                     "gradyan_kontrol_hatasi": hata_grad, "referans": ref,
                     "degerlendirmeye_uygun": uygun, "egitim_dosyasi_sha256": veri_sha}
                tum_egitim_kayitlari.append(m)
                np.savez_compressed(cikti / dosya_adi, w=w, b=b,
                    pca_ortalama=mu, pca_bilesenler=W[:, :k],
                    z_ortalama=mz, z_olcek=sd, l2=l2, negatif_katsayisi=oran,
                    bilesen_sayisi=k, kayip_gecmisi=np.array(gecmis), adim=adim,
                    son_gradyan_normu=norm, yakinsadi=norm < GRAD_TOL,
                    ogrenme_orani=OGRENME_ORANI, en_fazla_adim=MAX_ADIM,
                    gradyan_toleransi=GRAD_TOL,
                    referans_kontrol_gecti=ref["kontrol_gecti"],
                    egitim_dosyasi_sha256=veri_sha)
                print(f"  kayip={gecmis[-1]:.6f}, adim={adim}, kontroller={uygun}", flush=True)
                if uygun:
                    v = w / sd
                    q = W[:, :k] @ v
                    c = float(b - mu @ q - mz @ v)
                    modeller.append({"meta": m, "q": q, "c": c,
                                     "mu": mu, "W": W[:, :k], "mz": mz,
                                     "sd": sd, "w": w, "b": b})
        del X, Xc, Z_tam

    with open(cikti / "egitim_ve_kontrol_kaydi.json", "w", encoding="utf-8") as f:
        json.dump({"modeller": tum_egitim_kayitlari,
                   "pca_referans_kontrolleri": pca_kontrolleri,
                   "sklearn_surumu": sklearn.__version__, "numpy_surumu": np.__version__}, f, indent=2)
    if not modeller:
        raise RuntimeError("Kontrolleri gecen model yok. Egitim kaydini inceleyin.")

    # Tum modellerin dogrusal donusumlerini hizli ortak hesapta birlestir.
    # Her model ilk partide orijinal PCA->standardizasyon->lojistik akisiyla denetlenir.
    kernel = np.column_stack([m["q"] for m in modeller])
    sabit = np.array([m["c"] for m in modeller])
    nm, nh, nt = len(modeller), len(hastalar), len(ESIKLER)
    TP = np.zeros((nm, nh, nt), dtype=np.int64)
    FP, FN = np.zeros_like(TP), np.zeros_like(TP)
    bos_fp = np.zeros((nm, nt), dtype=np.int64)
    kacirilan = np.zeros_like(bos_fp)
    yuk = np.zeros(nh, dtype=np.int64)
    sayim_kontrol = False
    max_birlestirme_hatasi = 0.0
    print(f"\n{nm} uygun model, {nh} hasta ve {len(X_val)} TAM kesitte degerlendiriliyor.", flush=True)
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
            xx = windows[r, c].reshape(-1, 49).astype(np.float64)
            skor = xx @ kernel + sabit
            if i == 0 and bas == 0:
                for j, m in enumerate(modeller):
                    z = (xx - m["mu"]) @ m["W"]
                    direkt = ((z - m["mz"]) / m["sd"]) @ m["w"] + m["b"]
                    max_birlestirme_hatasi = max(max_birlestirme_hatasi,
                                                float(np.max(np.abs(direkt - skor[:, j]))))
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
            TP[j, h] += tp
            FP[j, h] += fp
            FN[j, h] += npos - tp
            if npos == 0:
                bos_fp[j] += fp
            else:
                kacirilan[j] += (tp + fp == 0)
        if npos > 0:
            sayim_kontrol = True
        if (i + 1) % 25 == 0 or i + 1 == len(X_val):
            print(f"Islenen kesit: {i+1}/{len(X_val)}", flush=True)

    assert np.array_equal(TP + FN, np.broadcast_to(yuk[None, :, None], TP.shape))
    pozitif = yuk > 0
    assert pozitif.any()
    dice, iou, duy = ortak.metrikler(TP, FP, FN)
    ortalama = dice[:, pozitif, :].mean(axis=1)
    medyan = np.median(dice[:, pozitif, :], axis=1)
    satirlar = []
    en_iyiler = []
    for j, m in enumerate(modeller):
        meta = m["meta"]
        t_best = int(np.argmax(ortalama[j]))
        en_iyiler.append({**meta, "esik": float(ESIKLER[t_best]),
                         "ortalama_hasta_dice": float(ortalama[j, t_best])})
        for t, esik in enumerate(ESIKLER):
            satirlar.append([f"1:{meta['oran']}", meta["k"], meta["l2"], float(esik),
                float(ortalama[j,t]), float(medyan[j,t]),
                float(iou[j,pozitif,t].mean()), float(duy[j,pozitif,t].mean()),
                int(bos_fp[j,t]), int(kacirilan[j,t]), meta["dosya"]])
    ortak.csv_yaz(cikti / "tum_ayarlar_dogrulama.csv", [
        "oran", "k", "l2", "esik", "ortalama_hasta_dice", "medyan_hasta_dice",
        "ortalama_hasta_iou", "ortalama_hasta_duyarlilik", "bos_kesit_fp_piksel",
        "kacirilan_tumorlu_kesit", "model_dosyasi"], satirlar)

    # Esitlikte once dusuk oran, sonra dusuk k, sonra dusuk L2, sonra dusuk esik.
    j, t = np.unravel_index(np.argmax(ortalama), ortalama.shape)
    secili = modeller[j]["meta"]
    hasta_satirlari = [[hasta, int(yuk[h]), int(TP[j,h,t]), int(FP[j,h,t]),
                       int(FN[j,h,t]), float(dice[j,h,t]), float(iou[j,h,t]),
                       float(duy[j,h,t])] for h, hasta in enumerate(hastalar)]
    ortak.csv_yaz(cikti / "secili_model_hasta_sonuclari.csv", [
        "hasta", "referans_piksel", "tp", "fp", "fn", "dice", "iou", "duyarlilik"], hasta_satirlari)
    np.savez_compressed(cikti / "tum_hasta_sayimlari.npz", TP=TP, FP=FP, FN=FN,
                        hasta=hastalar, referans_piksel=yuk, esikler=ESIKLER,
                        model_dosyalari=np.array([m["meta"]["dosya"] for m in modeller]))
    rapor = {"durum": "sinirli_aday_izgarasinda_dogrulama_secimi_test_sonucu_degil",
        "secili_model": {**secili, "esik": float(ESIKLER[t]),
            "ortalama_hasta_dice": float(ortalama[j,t]),
            "medyan_hasta_dice": float(medyan[j,t]),
            "ortalama_hasta_iou": float(iou[j,pozitif,t].mean()),
            "ortalama_hasta_duyarlilik": float(duy[j,pozitif,t].mean())},
        "olcut": "pozitif_referansli_hastalarda_ortalama_hasta_dice",
        "hasta_toplulastirma": "tum_kesitlerdeki_TP_FP_FN_sayilari_toplanir",
        "val_hasta_sayisi": nh, "pozitif_val_hasta_sayisi": int(pozitif.sum()),
        "val_kesit_sayisi": len(X_val), "test_verisi_kullanildi": False,
        "k_adaylari": K_ADAYLARI, "l2_adaylari": L2_ADAYLARI,
        "oran_adaylari": ORANLAR, "esik_adaylari": ESIKLER.tolist(),
        "denenen_model_sayisi": model_sayisi, "uygun_model_sayisi": nm,
        "esitlik_kurali": "dusuk_oran_k_l2_esik",
        "model_bazinda_en_iyiler": en_iyiler,
        "pca_referans_kontrolleri": pca_kontrolleri,
        "birlestirme_en_buyuk_skor_hatasi": max_birlestirme_hatasi,
        "hizli_esik_sayimi_dogrulandi": sayim_kontrol,
        "sklearn_surumu": sklearn.__version__, "numpy_surumu": np.__version__,
        "sure_saniye": time.perf_counter() - baslangic}
    with open(cikti / "secili_ayarlar.json", "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)

    print("\nHER ORANIN EN IYI AYARI:")
    for oran in ORANLAR:
        uygun = [m for m in en_iyiler if m["oran"] == oran]
        if uygun:
            en = max(uygun, key=lambda m: m["ortalama_hasta_dice"])
            print(f"1:{oran} | k={en['k']} | L2={en['l2']} | esik={en['esik']:.2f} | Dice={en['ortalama_hasta_dice']:.4f}")
    print(f"\nSECILEN: 1:{secili['oran']}, k={secili['k']}, L2={secili['l2']}, esik={ESIKLER[t]:.2f}")
    print(f"Ortalama hasta Dice: {ortalama[j,t]:.4f}")
    print(f"Gecerli model: {nm}/{model_sayisi} | sure: {rapor['sure_saniye']:.1f} saniye")
    print("Bunlar model seciminde kullanilan dogrulama sonuclaridir. Test acilmadi.")
    print("Ciktilar:", cikti.resolve())

    # Her L2 icin oran x k tablosu: hucreler, aday esikler arasindaki en iyi Dice.
    fig, axes = plt.subplots(1, len(L2_ADAYLARI), figsize=(14, 4))
    for ax, l2 in zip(axes, L2_ADAYLARI):
        tablo = np.full((len(ORANLAR), len(K_ADAYLARI)), np.nan)
        for en in en_iyiler:
            if en["l2"] == l2:
                tablo[ORANLAR.index(en["oran"]), K_ADAYLARI.index(en["k"])] = en["ortalama_hasta_dice"]
        im = ax.imshow(tablo, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(K_ADAYLARI)), labels=K_ADAYLARI)
        ax.set_yticks(range(len(ORANLAR)), labels=[f"1:{r}" for r in ORANLAR])
        ax.set_xlabel("PCA bilesen sayisi")
        ax.set_title(f"L2={l2}")
        for rr in range(len(ORANLAR)):
            for cc in range(len(K_ADAYLARI)):
                txt = "--" if np.isnan(tablo[rr,cc]) else f"{tablo[rr,cc]:.3f}"
                ax.text(cc, rr, txt, ha="center", va="center", color="white")
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.2, top=0.82, wspace=0.25)
    renk_ekseni = fig.add_axes([0.92, 0.2, 0.015, 0.62])
    fig.colorbar(im, cax=renk_ekseni, label="En iyi esikte ortalama hasta Dice")
    fig.suptitle("36 modelin tam dogrulama karsilastirmasi")
    fig.savefig(cikti / "ayar_karsilastirmasi.png", dpi=180)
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
