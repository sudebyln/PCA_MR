"""12. baglam deneyinin secilen modelinde sinirli 2B son islem deneyi.

python 13_son_islem.py
Gereken: 09_dogrulama.py, 10_ayar_taramasi.py, 11_doku_ozellikleri.py,
12_baglam_deneyi.py ve 12. deneyin kaydedilmis modeli.
Tum uygun dogrulama kesitleri kullanilir; test verisi acilmaz.
Son islem GERCEK MASKE ALMAZ; kaybolan lezyonlari geri getirecegi varsayilmaz.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

YONTEMLER=("ham","gauss1","gauss1_min16","gauss1_en_buyuk","gauss1_doldur_min16")
ESIKLER=np.round(np.arange(1,20)/20,2)


def modul(ad,yol):
    if not yol.is_file():raise FileNotFoundError(f"Ayni klasorde olmali: {yol.name}")
    s=importlib.util.spec_from_file_location(ad,yol)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def parcala(mask):
    lab,n=ndi.label(mask,structure=np.ones((3,3),dtype=bool))
    sayi=np.bincount(lab.ravel(),minlength=n+1);sayi[0]=0
    return lab,sayi,n


def temizle(mask,yontem):
    """Yalnizca tahmin maskesini kullanir. Referans maske ALMAZ."""
    if yontem in ("ham","gauss1"):return mask
    if yontem=="gauss1_doldur_min16":mask=ndi.binary_fill_holes(mask)
    lab,sayi,n=parcala(mask)
    if not n:return np.zeros_like(mask,dtype=bool)
    if yontem=="gauss1_en_buyuk":return lab==np.argmax(sayi)
    tut=sayi>=16;tut[0]=False
    return tut[lab]


def tahmin_et(image,m,baglam,doku):
    hazir=baglam.goruntu_hazirla(image)
    h,w=image.shape
    out=np.empty(h*w,dtype=float)
    for bas in range(0,h*w,4096):
        son=min(bas+4096,h*w);r,c=np.divmod(np.arange(bas,son),w)
        F=baglam.ozellik_al(hazir,r,c,doku)
        Z=(((F-m["ozellik_ortalama"])/m["ozellik_olcek"])-m["pca_ortalama"])@m["pca_bilesenler"]
        A=(Z-m["z_ortalama"])/m["z_olcek"]
        skor=baglam.hizli_skor(A,m["lin"],m["Q"],m["c0"],bool(m["karesel"]))
        out[bas:son]=np.exp(-np.logaddexp(0.,-skor))
    return out.reshape(h,w)


def calistir(args):
    start=time.perf_counter();root=Path(__file__).resolve().parent
    baglam=modul("baglam12",root/"12_baglam_deneyi.py")
    doku=modul("doku11",root/"11_doku_ozellikleri.py")
    ortak=modul("ortak09",root/"09_dogrulama.py")
    data=Path(args.veri) if args.veri else root/"veri_hazir"
    models=Path(args.modeller) if args.modeller else root/"ciktilar"/"12_baglam_deneyi"
    out=Path(args.cikti) if args.cikti else root/"ciktilar"/"13_son_islem"
    out.mkdir(parents=True,exist_ok=True)
    report=json.loads((models/"baglam_sonucu.json").read_text(encoding="utf-8"))
    modelpath=models/report["secili"]["model_dosyasi"]
    with np.load(modelpath) as z:m={k:z[k] for k in z.files}
    assert bool(m["kontroller_gecti"])
    assert str(m["ozellik_surumu"])=="context_v1"
    m["lin"],m["Q"],m["c0"]=baglam.hizli_skor_parametreleri(
        m["w"],float(m["b"]),m["phi_ortalama"],m["phi_olcek"],bool(m["karesel"]))
    train=ortak.csv_oku(data/"ids_train.csv");val=ortak.csv_oku(data/"ids_val.csv")
    patients,pid=np.unique([r["hasta"] for r in val],return_inverse=True)
    assert {r["hasta"] for r in train}.isdisjoint(set(patients))
    xv=np.load(data/"X_val.npy",mmap_mode="r");yv=np.load(data/"y_val.npy",mmap_mode="r")
    assert xv.shape==yv.shape and xv.shape[1:]==(256,256)
    assert len(val)==len(xv)
    assert [int(r["sira"]) for r in val]==list(range(len(val)))
    shape=(len(YONTEMLER),len(patients),len(ESIKLER))
    TP=np.zeros(shape,dtype=np.int64);FP=np.zeros_like(TP);FN=np.zeros_like(TP)
    load=np.zeros(len(patients),dtype=np.int64)
    bos_fp=np.zeros((len(YONTEMLER),len(ESIKLER)),dtype=np.int64)
    kacirilan=np.zeros_like(bos_fp)
    demo=None
    print(f"Model: {modelpath.name}. {len(patients)} hasta, {len(xv)} TAM kesit.",flush=True)
    for i in range(len(xv)):
        gt=yv[i].astype(bool);npos=int(gt.sum());h=pid[i]
        assert npos==int(val[i]["tumor_piksel"])
        load[h]+=npos
        p=tahmin_et(xv[i],m,baglam,doku)
        assert np.isfinite(p).all()
        smooth=ndi.gaussian_filter(p,sigma=1,mode="mirror")
        if demo is None and npos>0:demo=(i,np.array(xv[i]),np.array(yv[i]),p.copy(),smooth.copy())
        for j,method in enumerate(YONTEMLER):
            q=p if method=="ham" else smooth
            for t,threshold in enumerate(ESIKLER):
                pr=temizle(q>=threshold,method)
                tp=int(np.logical_and(pr,gt).sum());fp=int(np.logical_and(pr,~gt).sum())
                TP[j,h,t]+=tp;FP[j,h,t]+=fp;FN[j,h,t]+=npos-tp
                if not npos:bos_fp[j,t]+=fp
                elif not pr.any():kacirilan[j,t]+=1
        if (i+1)%25==0 or i+1==len(xv):print(f"Islenen kesit: {i+1}/{len(xv)}",flush=True)
    assert np.array_equal(TP+FN,np.broadcast_to(load[None,:,None],shape))
    positive=load>0
    dice,iou,recall=ortak.metrikler(TP,FP,FN)
    mean=dice[:,positive,:].mean(1)
    # Degisikliksiz tahminin 12. deneydeki puani yeniden uretmesi gerekir.
    ham_kontrol_farki=abs(float(mean[0].max())-float(report["secili"]["ortalama_hasta_dice"]))
    assert ham_kontrol_farki<1e-8, "12. deneyin temel puani yeniden uretilemedi."
    rows=[];bests=[]
    for j,method in enumerate(YONTEMLER):
        t=int(np.argmax(mean[j]))
        bests.append({"yontem":method,"esik":float(ESIKLER[t]),"ortalama_hasta_dice":float(mean[j,t])})
        for t,threshold in enumerate(ESIKLER):rows.append([method,float(threshold),float(mean[j,t]),
            float(iou[j,positive,t].mean()),float(recall[j,positive,t].mean()),
            int(bos_fp[j,t]),int(kacirilan[j,t])])
    ortak.csv_yaz(out/"son_islem_dogrulama.csv",["yontem","esik","ortalama_hasta_dice",
        "iou","duyarlilik","bos_kesit_fp_piksel","kacirilan_tumorlu_kesit"],rows)
    j,t=np.unravel_index(np.argmax(mean),mean.shape)
    ph=[[patient,int(load[h]),int(TP[j,h,t]),int(FP[j,h,t]),int(FN[j,h,t]),
         float(dice[j,h,t]),float(iou[j,h,t]),float(recall[j,h,t])] for h,patient in enumerate(patients)]
    ortak.csv_yaz(out/"secili_model_hasta_sonuclari.csv",["hasta","referans_piksel","tp","fp","fn","dice","iou","duyarlilik"],ph)
    np.savez_compressed(out/"hasta_sayimlari.npz",TP=TP,FP=FP,FN=FN,hasta=patients,
                        referans_piksel=load,esikler=ESIKLER,yontemler=np.array(YONTEMLER))
    result={"durum":"sinirli_2B_son_islem_deneyi_dogrulama_sonuclari",
        "secili":bests[j],"adaylar":bests,"test_kullanildi":False,
        "hasta_sayisi":len(patients),"kesit_sayisi":len(xv),
        "model_dosyasi":modelpath.name,"model_sha256":hashlib.sha256(modelpath.read_bytes()).hexdigest(),
        "esik_adaylari":ESIKLER.tolist(),"sigma":1,"minimum_alan":16,"baglilik":8,
        "delik_doldurma_arka_plan_bagliligi":4,"ham_kontrol_puan_farki":ham_kontrol_farki,
        "yontem_tanimi":{"ham":"p>=esik","gauss1":"Gaussian sigma1 -> esik",
            "gauss1_min16":"Gaussian sigma1 -> esik -> 16 pikselden kucuk bilesenleri sil",
            "gauss1_en_buyuk":"Gaussian sigma1 -> esik -> alan olarak en buyuk 2B bileseni tut",
            "gauss1_doldur_min16":"Gaussian sigma1 -> esik -> delik doldur -> min16"},
        "hasta_puani":"tum_kesitlerde_TP_FP_FN_toplanir",
        "sure_saniye":time.perf_counter()-start}
    with open(out/"son_islem_sonucu.json","w",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print("\nSON ISLEM SONUCLARI:")
    for b in bests:print(f"{b['yontem']}: esik={b['esik']:.2f}, ortalama hasta Dice={b['ortalama_hasta_dice']:.4f}")
    print(f"SECILEN: {YONTEMLER[j]}, esik={ESIKLER[t]:.2f}, Dice={mean[j,t]:.4f}")
    print(f"Sure: {result['sure_saniye']:.1f} saniye. Test verisi acilmadi.")
    print("Ciktilar:",out.resolve())
    fig,ax=plt.subplots(figsize=(11,5))
    for jj,method in enumerate(YONTEMLER):ax.plot(ESIKLER,mean[jj],marker=".",label=method)
    ax.set(xlabel="Karar esigi",ylabel="Ortalama hasta Dice",ylim=(0,1),title="Ayni modelde sinirli 2B son islem karsilastirmasi")
    ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/"son_islem_karsilastirmasi.png",dpi=180)
    if demo is not None:
        ix,img,gt,p,sm=demo
        raw_threshold=float(report["secili"]["esik"])
        raw=p>=raw_threshold
        final=temizle((p if YONTEMLER[j]=="ham" else sm)>=ESIKLER[t],YONTEMLER[j])
        f,axes=plt.subplots(1,4,figsize=(14,4))
        for a,image,title in zip(axes,[img,gt,raw,final],["MR","Gercek maske",f"Ham tahmin t={raw_threshold:.2f}",f"{YONTEMLER[j]} t={ESIKLER[t]:.2f}"]):
            a.imshow(image,cmap="gray",vmin=0,vmax=1);a.set_title(title);a.axis("off")
        f.suptitle(f"Gosterim: ilk pozitif dogrulama kesiti ({ix}); hasta ortalamasi degildir")
        f.tight_layout();f.savefig(out/"ilk_kesit_karsilastirmasi.png",dpi=180)
        np.savez_compressed(out/"ilk_kesit_karsilastirmasi.npz",kesit_indeksi=ix,
                            olasilik=p,gercek_maske=gt,ham_tahmin=raw.astype(np.uint8),
                            son_tahmin=final.astype(np.uint8),esik=ESIKLER[t],yontem=YONTEMLER[j])
    if args.no_show:plt.close("all")
    else:plt.show()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--veri");p.add_argument("--modeller");p.add_argument("--cikti")
    p.add_argument("--no-show",action="store_true")
    with threadpool_limits(limits=1):calistir(p.parse_args())
