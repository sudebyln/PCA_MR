"""SINIRLI ek deney: goruntu baglami -> PCA20 -> lojistik regresyon.

python 12_baglam_deneyi.py
Gereken: 09_dogrulama.py, 10_ayar_taramasi.py, 11_doku_ozellikleri.py.
Oran 1:3 ve L2=0.001 sabit. Ayni egitim merkezleri, ayni hasta ayrimi.
Iki aday: (1) PCA20-LR (2) PCA20 -> karesel ozellik genisletme -> LR.
IKINCI ADAY, yalın PCA-LR ile ayni yontem olarak sunulmaz.
Yalnizca egitim ve dogrulama dosyalari acilir; test kullanilmaz.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy import ndimage as ndi
import sklearn
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from numpy.lib.stride_tricks import sliding_window_view

L2 = 0.001
ESIKLER = np.round(np.arange(1, 20) / 20, 2)


def modul(ad, yol):
    if not yol.is_file():
        raise FileNotFoundError(f"Bu dosyayla ayni klasorde olmali: {yol.name}")
    s = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def goruntu_hazirla(goruntu):
    """SADECE goruntu: referans maske veya hasta etiketi ALMAZ.

    On plan = I>0.04, kapama(2), en buyuk bagli bilesen, delik doldurma.
    Bu bir TUMOR maskesi ya da dogrulanmis beyin maskesi DEGILDIR.
    Tahmin piksellerini dislamak icin degil, ozellik cikarmak icin kullanilir.
    """
    I = np.asarray(goruntu, dtype=np.float64)
    h, w = I.shape
    H = ndi.binary_closing(I > 0.04, iterations=2)
    lab, n = ndi.label(H)
    if n:
        sayi = np.bincount(lab.ravel()); sayi[0] = 0
        H = ndi.binary_fill_holes(lab == np.argmax(sayi))
        rr, cc = np.nonzero(H)
        cy, cx = (rr.min()+rr.max())/2, (cc.min()+cc.max())/2
        hy, hx = max((rr.max()-rr.min())/2, 1), max((cc.max()-cc.min())/2, 1)
        q10, med, q90 = np.quantile(I[H], [.1, .5, .9])
        yayilim = max(float(q90-q10), .05)
        dist = ndi.distance_transform_edt(H)
        dist /= max(float(dist.max()), 1)
    else:
        H = np.zeros_like(I, dtype=bool)
        cy, cx, hy, hx = (h-1)/2, (w-1)/2, h/2, w/2
        med, yayilim = 0., 1.
        dist = np.zeros_like(I)
    rows, cols = np.mgrid[:h, :w]
    y, x = (rows-cy)/hy, (cols-cx)/hx
    z = (I-med)/yayilim
    maps = [x, y, x*x, y*y, x*y, np.abs(x), dist, H.astype(float), z, z*z]
    names = ["x", "y", "x2", "y2", "xy", "abs_x", "onplan_sinir_mesafesi",
             "goruntu_onplani", "goruntu_goreli_yogunluk", "goreli_yogunluk2"]
    mirror_coords = np.array([rows, 2*cx-cols], dtype=float)
    I2 = I*I
    for size in (15, 31, 63):
        mu = ndi.uniform_filter(I, size=size, mode="mirror")
        std = np.sqrt(np.maximum(ndi.uniform_filter(I2, size=size, mode="mirror")-mu*mu, 0))
        aynali = ndi.map_coordinates(mu, mirror_coords, order=1, mode="mirror")
        maps.extend([mu, std, (I-mu)/(std+.02), (mu-med)/yayilim,
                     (mu-aynali)/yayilim])
        names.extend([f"ortalama_{size}", f"std_{size}", f"merkez_kontrast_{size}",
                      f"goreli_ortalama_{size}", f"sag_sol_fark_{size}"])
    for sigma in (1, 3):
        maps.append(ndi.gaussian_gradient_magnitude(I, sigma=sigma, mode="mirror")/yayilim)
        names.append(f"gradyan_buyuklugu_{sigma}")
    haritalar = np.stack(maps, axis=-1)
    assert np.isfinite(haritalar).all()
    windows = sliding_window_view(np.pad(I, 3, mode="reflect"), (7, 7))
    return windows, haritalar, names


def ozellik_al(hazir, r, c, doku):
    win, maps, _ = hazir
    raw = win[r, c].reshape(-1, 49)
    return np.column_stack([doku.doku_ozellikleri(raw), maps[r, c]])


def phi_uret(A, quadratic):
    if not quadratic:
        return A
    ii, jj = np.triu_indices(A.shape[1])
    return np.column_stack([A, A[:, ii]*A[:, jj]])


def hizlandirilmis_gradyan(A, y, l2, egitim, initial=None):
    """Analitik gradyanla FISTA ve en fazla 5 Newton son duzeltmesi.

    Lojistik Hessian icin p(1-p)<=1/4 ust sinirindan guvenli adim.
    Amac fonksiyonu ve b'nin cezasiz olmasi onceki egitimle aynidir.
    """
    d = A.shape[1]
    G = np.empty((d+1,d+1))
    G[:d,:d] = A.T@A/len(y)
    G[:d,-1] = G[-1,:d] = A.mean(0)
    G[-1,-1] = 1
    H = .25*G
    H[:d,:d] += l2*np.eye(d)
    lr = 1/float(np.linalg.eigvalsh(H)[-1])
    theta = np.zeros(d+1) if initial is None else initial.copy()
    v = theta.copy(); t = 1.
    loss, dw, db = egitim.kayip_gradyan(A,y,theta[:-1],theta[-1],l2)
    hist = [loss]
    for step in range(1, 5001):
        _, dw, db = egitim.kayip_gradyan(A,y,v[:-1],v[-1],l2)
        new = v-lr*np.r_[dw,db]
        nl, nw, nb = egitim.kayip_gradyan(A,y,new[:-1],new[-1],l2)
        if nl > loss + 1e-12:
            t = 1.
            _, dw, db = egitim.kayip_gradyan(A,y,theta[:-1],theta[-1],l2)
            new = theta-lr*np.r_[dw,db]
            nl, nw, nb = egitim.kayip_gradyan(A,y,new[:-1],new[-1],l2)
        norm = float(np.linalg.norm(np.r_[nw,nb]))
        assert np.isfinite(nl) and np.isfinite(norm)
        hist.append(nl)
        if step%100==0:
            print(f"  adim {step}: kayip={nl:.6f}, gradyan={norm:.3e}", flush=True)
        if norm<1e-6:
            theta, loss = new, nl
            break
        tn=(1+np.sqrt(1+4*t*t))/2
        v = new+((t-1)/tn)*(new-theta)
        theta, loss, t = new, nl, tn
    # Daha sıkı nihai toleransa binlerce kucuk adimla degil Hessian ile ulas.
    polish = 0
    for _ in range(5):
        loss, dw, db = egitim.kayip_gradyan(A,y,theta[:-1],theta[-1],l2)
        grad = np.r_[dw,db]
        norm = float(np.linalg.norm(grad))
        if norm < 1e-9:
            break
        skor = A@theta[:-1]+theta[-1]
        p = np.exp(-np.logaddexp(0.,-skor))
        agirlik = p*(1-p)
        Hess = np.empty((d+1,d+1))
        Hess[:d,:d] = A.T@(A*agirlik[:,None])/len(y)+l2*np.eye(d)
        Hess[:d,-1] = Hess[-1,:d] = A.T@agirlik/len(y)
        Hess[-1,-1] = agirlik.mean()
        Hess = (Hess+Hess.T)/2
        delta = np.linalg.solve(Hess,grad)
        scale = 1.
        for _ in range(20):
            aday = theta-scale*delta
            nl, _, _ = egitim.kayip_gradyan(A,y,aday[:-1],aday[-1],l2)
            if nl <= loss+1e-14:
                theta = aday
                hist.append(nl)
                polish += 1
                break
            scale *= .5
    _, dw, db = egitim.kayip_gradyan(A,y,theta[:-1],theta[-1],l2)
    norm = float(np.linalg.norm(np.r_[dw,db]))
    return theta[:-1], float(theta[-1]), hist, step+polish, norm, lr


def hizli_skor_parametreleri(w, b, pm, ps, quadratic, d=20):
    coef = w/ps
    sabit = float(b-pm@coef)
    linear = coef[:d]
    Q = np.zeros((d,d))
    if quadratic:
        ii,jj = np.triu_indices(d)
        Q[ii,jj] = coef[d:]
        Q = (Q+Q.T)/2
    return linear, Q, sabit


def hizli_skor(A, linear, Q, sabit, quadratic):
    s = A@linear+sabit
    if quadratic:
        s += np.sum((A@Q)*A,axis=1)
    return s


def calistir(args):
    start = time.perf_counter()
    root = Path(__file__).resolve().parent
    ortak=modul("ortak09",root/"09_dogrulama.py")
    egitim=modul("egitim10",root/"10_ayar_taramasi.py")
    doku=modul("doku11",root/"11_doku_ozellikleri.py")
    data=Path(args.veri) if args.veri else root/"veri_hazir"
    samples=Path(args.ornekler) if args.ornekler else root/"ciktilar"
    out=Path(args.cikti) if args.cikti else samples/"12_baglam_deneyi"
    out.mkdir(parents=True,exist_ok=True)
    train=ortak.csv_oku(data/"ids_train.csv"); val=ortak.csv_oku(data/"ids_val.csv")
    patients,pid=np.unique([r["hasta"] for r in val],return_inverse=True)
    assert {r["hasta"] for r in train}.isdisjoint(set(patients))
    xt=np.load(data/"X_train.npy",mmap_mode="r")
    yt=np.load(data/"y_train.npy",mmap_mode="r")
    xv=np.load(data/"X_val.npy",mmap_mode="r")
    yv=np.load(data/"y_val.npy",mmap_mode="r")
    assert xt.shape==yt.shape and xv.shape==yv.shape
    assert len(train)==len(xt) and len(val)==len(xv)
    assert [int(r["sira"]) for r in train]==list(range(len(train)))
    assert [int(r["sira"]) for r in val]==list(range(len(val)))
    source=samples/"egitim_yamalari_1_3.npz"
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as z:
        raw=z["X"].astype(np.float64); y=z["y"].astype(float); coords=z["konumlar"]
    assert np.array_equal(y,yt[tuple(coords.T)])
    assert np.array_equal(raw[:,24],xt[tuple(coords.T)])
    # Goruntuye bagli ozellikler icin her egitim kesitini bir kez isleriz.
    cache=out/"egitim_baglam_1_3.npz"
    F=None
    if cache.is_file():
        with np.load(cache) as z:
            if str(z["egitim_sha256"])==sha and str(z["ozellik_surumu"])=="context_v1":
                F=z["F"].astype(np.float64); extra_names=z["ek_ozellik_adlari"].tolist()
                assert len(F)==len(y)
    if F is None:
        used=np.unique(coords[:,0])
        for j,s in enumerate(used,1):
            take=coords[:,0]==s
            prepared=goruntu_hazirla(xt[s])
            f=ozellik_al(prepared,coords[take,1],coords[take,2],doku)
            assert np.array_equal(f[:,:49],raw[take])
            if j==1:
                F=np.empty((len(y),f.shape[1]),dtype=np.float64)
                extra_names=prepared[2]
            F[take]=f
            if j%100==0 or j==len(used):
                print(f"Egitim baglam ozellikleri: {j}/{len(used)} kesit",flush=True)
        np.savez_compressed(cache,F=F,egitim_sha256=sha,ozellik_surumu="context_v1",
                            ek_ozellik_adlari=np.array(extra_names))
    assert np.isfinite(F).all()
    fm=F.mean(0); fs=np.where(F.std(0)>1e-8,F.std(0),1.)
    Fs=(F-fm)/fs; mu=Fs.mean(0); Fc=Fs-mu
    vals,W=np.linalg.eigh(Fc.T@Fc/(len(Fc)-1))
    order=np.argsort(vals)[::-1]; W=W[:,order[:20]]
    refpca=PCA(n_components=20,svd_solver="full").fit(Fs)
    assert np.allclose(vals[order[:20]],refpca.explained_variance_,atol=1e-10,rtol=1e-6)
    assert np.max(np.abs(W@W.T-refpca.components_.T@refpca.components_))<1e-7
    Z=(Fc@W).astype(np.float32).astype(np.float64)
    mz=Z.mean(0); sz=np.where(Z.std(0)>1e-8,Z.std(0),1.)
    A=(Z-mz)/sz
    models=[]; records=[]
    for quadratic in (False,True):
        tag="PCA20_karesel_LR" if quadratic else "PCA20_LR"
        P=phi_uret(A,quadratic)
        pm=P.mean(0); ps=np.where(P.std(0)>1e-8,P.std(0),1.)
        B=np.ascontiguousarray((P-pm)/ps)
        print(f"\n{tag} egitiliyor. LR giris boyutu: {B.shape[1]}",flush=True)
        graderr=egitim.gradyan_kontrol(B,y,L2)
        initial=None
        eski=out/(tag+".npz")
        if eski.is_file():
            with np.load(eski) as z:
                if (str(z["egitim_sha256"])==sha
                    and str(z["ozellik_surumu"])=="context_v1"
                    and np.isclose(float(z["l2"]),L2)
                    and bool(z["karesel"])==quadratic
                    and z["w"].shape==(B.shape[1],)):
                    initial=np.r_[z["w"],float(z["b"])]
        w,b,hist,steps,norm,lr=hizlandirilmis_gradyan(B,y,L2,egitim,initial)
        ref=egitim.referans_kontrol(B,y,w,b,L2)
        valid=bool(norm<1e-9 and ref["kontrol_gecti"])
        rec={"ad":tag,"karesel":quadratic,"lr_giris_boyutu":B.shape[1],"l2":L2,
             "adim":steps,"son_kayip":hist[-1],"gradyan_normu":norm,
             "ogrenme_orani":lr,"gradyan_kontrol_hatasi":graderr,"referans":ref,
             "kontroller_gecti":valid,"model_dosyasi":tag+".npz",
             "gradyan_toleransi":1e-9,"maksimum_hizlandirilmis_adim":5000,
             "maksimum_newton_adimi":5,"warm_start":initial is not None,
             "optimizasyon":"FISTA_yeniden_baslatma_ve_Newton_son_duzeltmesi"}
        records.append(rec)
        np.savez_compressed(out/(tag+".npz"),w=w,b=b,ozellik_ortalama=fm,
            ozellik_olcek=fs,pca_ortalama=mu,pca_bilesenler=W,z_ortalama=mz,z_olcek=sz,
            phi_ortalama=pm,phi_olcek=ps,karesel=quadratic,l2=L2,
            ozellik_surumu="context_v1",negatif_katsayisi=3,bilesen_sayisi=20,
            egitim_sha256=sha,kayip_gecmisi=np.array(hist),kontroller_gecti=valid,
            gradyan_toleransi=1e-9,maksimum_hizlandirilmis_adim=5000,
            maksimum_newton_adimi=5,warm_start=initial is not None)
        print(f"  kayip={hist[-1]:.6f}, adim={steps}, kontroller={valid}",flush=True)
        if valid:
            lin,Q,c0 = hizli_skor_parametreleri(w,b,pm,ps,quadratic)
            models.append({"meta":rec,"pm":pm,"ps":ps,"w":w,"b":b,
                           "quadratic":quadratic,"lin":lin,"Q":Q,"c0":c0})
    with open(out/"egitim_kaydi.json","w",encoding="utf-8") as f:json.dump(records,f,indent=2)
    if not models:raise RuntimeError("Kontrolleri gecen aday yok; egitim kaydini inceleyin.")
    nm,nh,nt=len(models),len(patients),len(ESIKLER)
    TP=np.zeros((nm,nh,nt),dtype=np.int64);FP=np.zeros_like(TP);FN=np.zeros_like(TP)
    load=np.zeros(nh,dtype=np.int64)
    print(f"\n{nm} aday, {nh} hasta, {len(xv)} TAM kesit. Test kullanilmiyor.",flush=True)
    for i in range(len(xv)):
        prepared=goruntu_hazirla(xv[i])
        gt=yv[i].reshape(-1).astype(bool);npos=int(gt.sum());h=pid[i]
        assert npos==int(val[i]["tumor_piksel"])
        load[h]+=npos
        probs=np.empty((nm,65536))
        for bas in range(0,65536,4096):
            son=min(bas+4096,65536);rr,cc=np.divmod(np.arange(bas,son),256)
            f=ozellik_al(prepared,rr,cc,doku)
            z=(((f-fm)/fs)-mu)@W
            a=(z-mz)/sz
            for j,m in enumerate(models):
                score=hizli_skor(a,m["lin"],m["Q"],m["c0"],m["quadratic"])
                if i==0 and bas==0:
                    p=phi_uret(a,m["quadratic"])
                    dogrudan=((p-m["pm"])/m["ps"])@m["w"]+m["b"]
                    assert np.allclose(score,dogrudan,atol=1e-10,rtol=1e-10)
                probs[j,bas:son]=np.exp(-np.logaddexp(0.,-score))
        assert np.isfinite(probs).all()
        for j in range(nm):
            tp,fp=ortak.esik_sayimlari(probs[j],gt,ESIKLER)
            TP[j,h]+=tp;FP[j,h]+=fp;FN[j,h]+=npos-tp
        if (i+1)%25==0 or i+1==len(xv):print(f"Islenen kesit: {i+1}/{len(xv)}",flush=True)
    assert np.array_equal(TP+FN,np.broadcast_to(load[None,:,None],TP.shape))
    positive=load>0;dice,iou,recall=ortak.metrikler(TP,FP,FN)
    mean=dice[:,positive,:].mean(1)
    rows=[]; bests=[]
    for j,m in enumerate(models):
        t=int(np.argmax(mean[j]))
        bests.append({**m["meta"],"esik":float(ESIKLER[t]),"ortalama_hasta_dice":float(mean[j,t])})
        for t,th in enumerate(ESIKLER):rows.append([m["meta"]["ad"],float(th),float(mean[j,t]),
            float(iou[j,positive,t].mean()),float(recall[j,positive,t].mean())])
    ortak.csv_yaz(out/"baglam_dogrulama.csv",["model","esik","ortalama_hasta_dice","iou","duyarlilik"],rows)
    j,t=np.unravel_index(np.argmax(mean),mean.shape)
    ph=[[patient,int(load[h]),int(TP[j,h,t]),int(FP[j,h,t]),int(FN[j,h,t]),
         float(dice[j,h,t]),float(iou[j,h,t]),float(recall[j,h,t])] for h,patient in enumerate(patients)]
    ortak.csv_yaz(out/"secili_model_hasta_sonuclari.csv",["hasta","referans_piksel","tp","fp","fn","dice","iou","duyarlilik"],ph)
    np.savez_compressed(out/"hasta_sayimlari.npz",TP=TP,FP=FP,FN=FN,hasta=patients,
                        referans_piksel=load,esikler=ESIKLER,model_adlari=np.array([m["meta"]["ad"] for m in models]))
    report={"durum":"ek_baglam_deneyi_dogrulama_sonuclari","secili":bests[j],
            "adaylar":bests,"test_kullanildi":False,"hasta_sayisi":nh,"kesit_sayisi":len(xv),
            "ornek_merkezleri_degisti":False,"negatif_katsayisi":3,"egitim_sha256":sha,
            "baglam_ozellikleri":extra_names,"toplam_giris_ozelligi":F.shape[1],
            "standartlastirma_ve_pca":"yalnizca_egitimden",
            "hasta_puani":"tum_kesitlerde_TP_FP_FN_toplami",
            "sklearn":sklearn.__version__,"scipy":scipy.__version__,"numpy":np.__version__,
            "sure_saniye":time.perf_counter()-start}
    with open(out/"baglam_sonucu.json","w",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print("\nADAY SONUCLARI:")
    for b in bests:print(f"{b['ad']}: esik={b['esik']:.2f}, ortalama hasta Dice={b['ortalama_hasta_dice']:.4f}")
    print(f"Toplam sure: {report['sure_saniye']:.1f} saniye")
    print("Bunlar dogrulama sonuclaridir. Test acilmadi.")
    print("Ciktilar:",out.resolve())
    fig,ax=plt.subplots(figsize=(9,5))
    for j,m in enumerate(models):ax.plot(ESIKLER,mean[j],marker="o",label=m["meta"]["ad"])
    ax.axhline(.3347,ls="--",color="gray",label="Onceki doku deneyi: 0.3347")
    ax.set(xlabel="Karar esigi",ylabel="Ortalama hasta Dice",ylim=(0,1),title="Sinirli baglam deneyi - ayni dogrulama hastalari")
    ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/"baglam_karsilastirmasi.png",dpi=180)
    if args.no_show:plt.close(fig)
    else:plt.show()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--veri");p.add_argument("--ornekler");p.add_argument("--cikti")
    p.add_argument("--no-show",action="store_true")
    with threadpool_limits(limits=1):calistir(p.parse_args())
