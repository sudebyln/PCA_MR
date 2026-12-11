"""VS Code'da adim adim bolge secimi deneyi.

1) --adim kontrol : 0.7188 sonucunu mevcut kayitlardan kontrol et, resmi goster.
2) --adim secim   : YALNIZ egitim hastalarinda kurallari karsilastir ve sabitle.
3) --adim olc     : Sabitlenen kurali dogrulamada bir kez degerlendir.

PCA ve piksel lojistik modelinin agirliklari degistirilmez. Test acilmaz.
Bu betik proje dosyalarini degistirmez; ciktilar ayri klasore yazilir.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.dont_write_bytecode = True

# Sonuclar gorulmeden belirlenen adaylar. Hasta isimlerine ozel kural YOK.
KURALLAR = ('tek_bolge', 'ilk_iki_bolge', 'kalite025', 'kalite050', 'beklenen_dice')


def modul_oku(ad, yol):
    if not yol.is_file():
        raise FileNotFoundError(f'Gereken dosya eksik: {yol}')
    spec = importlib.util.spec_from_file_location(ad, yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def csv_oku(yol):
    with open(yol, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha256(yol):
    with open(yol, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_yaz(yol, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(veri, indent=2, ensure_ascii=False), encoding='utf-8')


def ortam_hazirla(proje):
    bolge = modul_oku('bolge17', proje / '17_bolge_secimi.py')
    komsu = modul_oku('komsu14', proje / '14_komsu_kesit.py')
    onceki = proje / 'ciktilar/17_bolge_secimi'
    plan = json.loads((onceki / 'egitimden_secim.json').read_text(encoding='utf-8'))
    if plan['selected_mode'] != 'top1' or plan['frozen_policy'] != 'learned':
        raise ValueError('Bu deney mevcut top1/learned 17. adim modeli icin hazirlandi.')
    with np.load(onceki / 'bolge_kalitesi.npz', allow_pickle=False) as z:
        kalite_modeli = dict(z)
    egitim = csv_oku(proje / 'veri_hazir/ids_train.csv')
    dogrulama = csv_oku(proje / 'veri_hazir/ids_val.csv')
    if {r['hasta'] for r in egitim} & {r['hasta'] for r in dogrulama}:
        raise ValueError('Egitim ve dogrulama hastalari cakisti.')
    return bolge, komsu, plan, kalite_modeli, egitim, dogrulama


def kayitlari_oku(proje, bolge, komsu, plan, satirlar, kume):
    """17. adimin TAM olarak ayni model/veri onbellek anahtarlarini dogrula."""
    data = proje / 'veri_hazir'
    model_dizini = proje / 'ciktilar/16_pca_bilgi_kontrolu'
    if kume == 'egitim':
        model = model_dizini / f"ic_egitim_pca{plan['pixel_components']}.npz"
        hastalar = set(plan['training_patients'])
        secili = [i for i, r in enumerate(satirlar) if r['hasta'] in hastalar]
        ek = 'train'
        asama = 'Training region collection'
    else:
        model = model_dizini / 'secili_model.npz'
        secili = list(range(len(satirlar)))
        ek = 'val'
        asama = 'Validation region collection'
    # mtime ve boyut da 17. adimda kullanilan kimligin parcasi.
    metadata = [(p.stat().st_size, p.stat().st_mtime_ns)
                for p in (data / f'X_{ek}.npy', data / f'y_{ek}.npy')]
    veri_sha = hashlib.sha256(json.dumps([satirlar, metadata], sort_keys=True).encode()).hexdigest()
    model_sha = sha256(model)
    esik = float(plan['pixel_threshold'])
    satir_secimi = [satirlar[i] for i in secili]
    sonuc = []
    for hasta, yerel in komsu.consecutive_runs(satir_secimi):
        indisler = np.asarray(secili)[yerel]
        anahtar = hashlib.sha256((bolge.VERSION + model_sha + veri_sha + str(esik) +
                                 str(indisler.tolist()) + asama).encode()).hexdigest()[:24]
        dosya = proje / 'ciktilar/17_bolge_secimi/bolge_onbellek' / (anahtar + '.npz')
        if not dosya.is_file():
            raise FileNotFoundError('17. adim onbellegi bu model/veriyle eslesmedi. '
                                    'Once hata mesajini paylas; 17. adimi hemen yeniden calistirma. '
                                    f'Eksik: {dosya.name}')
        with np.load(dosya, allow_pickle=False) as z:
            kayit = {k:z[k] for k in z.files if k != 'labels'}
        kayit['patient'] = str(kayit['patient'])
        assert kayit['patient'] == hasta and np.array_equal(kayit['indices'], indisler)
        kayit['_labels_path'] = str(dosya)
        sonuc.append(kayit)
    return sonuc


def bolge_sec(kayit, model, kural):
    """Karar SADECE goruntu/tahmin ozelliklerinden verilir. tp veya maske okunmaz."""
    ozellik = kayit['features']
    if len(ozellik) == 0:
        return np.empty(0, dtype=int)
    skor = ((ozellik-model['mean'])/model['scale'])@model['w'] + model['bias']
    kalite = np.exp(-np.logaddexp(0., -skor))
    boyut = kayit['sizes']
    tahmini_toplam = np.dot(kalite, boyut)
    tek_dice = 2*kalite*boyut / np.maximum(tahmini_toplam+boyut, 1e-12)
    if kural == 'tek_bolge':
        sira = np.lexsort((boyut, tek_dice))
        return kayit['ids'][sira[-1:]]
    if kural == 'ilk_iki_bolge':
        sira = np.lexsort((boyut, tek_dice))
        return kayit['ids'][sira[-2:]]
    if kural.startswith('kalite'):
        esik = int(kural[6:]) / 100
        return kayit['ids'][kalite >= esik]
    if kural == 'beklenen_dice':
        sira = np.argsort(-kalite, kind='stable')
        toplam_tp = np.cumsum(kalite[sira]*boyut[sira])
        toplam_boyut = np.cumsum(boyut[sira])
        puan = 2*toplam_tp / np.maximum(tahmini_toplam+toplam_boyut, 1e-12)
        adet = int(np.argmax(puan)) + 1
        return kayit['ids'][sira[:adet]]
    raise ValueError(kural)


def ozet(kayitlar, sayimlar, bolge, komsu):
    return bolge.aggregate(kayitlar, sayimlar, komsu)


def tablo_yaz(sonuclar):
    print('\nKural                 Hasta Dice   Duyarlilik   Kesinlik   Tamamen kacirilan', flush=True)
    for ad, r in sonuclar.items():
        print(f"{ad:21s} {r['mean_patient_dice']:.4f}       {r['mean_recall']:.4f}        "
              f"{r['mean_precision']:.4f}      {r['zero_overlap_patients']}", flush=True)


def sonuc_paneli(args, sonuclar, baslik, hastalar=None, mevcut=None, yeni=None):
    """Sayisal sonuclari ayni olcekte, okunabilir grafiklerle goster."""
    import matplotlib.pyplot as plt
    adlar=list(sonuclar)
    renkler=('#64748b','#0f766e','#2563eb')
    fig=plt.figure(figsize=(13,7),layout='constrained',facecolor='#f8fafc')
    grid=fig.add_gridspec(2,2,height_ratios=(1,1.35))
    ax=fig.add_subplot(grid[0,0]); ax2=fig.add_subplot(grid[0,1])
    x=np.arange(len(adlar))
    for j,(alan,etiket) in enumerate((('mean_patient_dice','Dice'),('mean_recall','Duyarlilik'),('mean_precision','Kesinlik'))):
        deger=[sonuclar[k][alan] for k in adlar]
        bars=ax.bar(x+(j-1)*.24,deger,.24,label=etiket,color=renkler[j])
        ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=2)
    ax.set(ylim=(0,1.12),title='Ortalama hasta sonuclari')
    ax.set_xticks(x,[s.replace('_','\n') for s in adlar],fontsize=8)
    ax.set_yticks(np.arange(0,1.01,.2)); ax.legend(ncols=3,fontsize=8)
    kacirilan=[sonuclar[k]['zero_overlap_patients'] for k in adlar]
    bars=ax2.bar(x,kacirilan,color='#dc2626',width=.55)
    ax2.bar_label(bars,fmt='%d',padding=3)
    ax2.set(title='Tumorle hic ortusmeyen hasta sayisi',ylim=(0,max(1,max(kacirilan))+1))
    ax2.set_xticks(x,[s.replace('_','\n') for s in adlar],fontsize=8)
    ax3=fig.add_subplot(grid[1,:])
    if hastalar is not None:
        xx=np.arange(len(hastalar))
        if yeni is None:
            bars=ax3.bar(xx,mevcut,color='#0f766e')
        else:
            ax3.bar(xx-.2,mevcut,.4,label='Mevcut',color='#64748b')
            ax3.bar(xx+.2,yeni,.4,label='Yeni',color='#0f766e'); ax3.legend()
        ax3.set_xticks(xx,[str(h).replace('TCGA_','') for h in hastalar],rotation=45,ha='right',fontsize=8)
        ax3.set(title='Butun kesitler toplanarak hesaplanan hasta Dice',ylim=(0,1.05))
        ax3.axhline(.8,color='#b45309',ls='--',lw=1)
    else:
        ax3.axis('off')
        tablo=[[k,f"{sonuclar[k]['mean_patient_dice']:.4f}",f"{sonuclar[k]['mean_recall']:.4f}",
                f"{sonuclar[k]['mean_precision']:.4f}",str(sonuclar[k]['zero_overlap_patients'])] for k in adlar]
        t=ax3.table(cellText=tablo,colLabels=['Kural','Dice','Duyarlilik','Kesinlik','Kacirilan hasta'],loc='center',cellLoc='center')
        t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1,1.7)
    for axis in (ax,ax2,ax3):
        if axis.axison: axis.grid(axis='y',alpha=.15); axis.set_axisbelow(True)
    fig.suptitle(baslik+'\nBu puanlar bagimsiz test sonucu degildir.',fontsize=14,fontweight='bold')
    fig.savefig(args.cikti/f'{args.adim}_sonuc_paneli.png',dpi=140)
    if args.grafiksiz: plt.close(fig)


def grafikleri_goster(args, kayitlar, model, bolge, komsu, yeni_kural=None):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    data = args.proje / 'veri_hazir'
    goruntuler = np.load(data / 'X_val.npy', mmap_mode='r')
    maskeler = np.load(data / 'y_val.npy', mmap_mode='r')
    kayit = next((r for r in kayitlar if r['patient'] == args.hasta), None)
    if kayit is None:
        raise ValueError('Hasta bu dogrulama kayitlarinda yok: ' + args.hasta)
    with np.load(kayit['_labels_path'], allow_pickle=False) as z:
        etiket = z['labels']
    secili = bolge_sec(kayit, model, yeni_kural or 'tek_bolge')
    tahmin = np.isin(etiket, secili)
    indisler = kayit['indices'].astype(int)
    pozitif = np.flatnonzero(maskeler[indisler].sum((1,2)) > 0)
    baslangic = int(pozitif[len(pozitif)//2]) if len(pozitif) else len(indisler)//2
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.8))
    fig.subplots_adjust(bottom=.23, top=.82)
    slider_ax = fig.add_axes((.2, .07, .6, .04))
    slider = Slider(slider_ax, 'Kesit', 0, max(len(indisler)-1, 1), valinit=baslangic, valstep=1)
    def ciz(deger):
        yerel = min(int(deger), len(indisler)-1)
        indis = int(indisler[yerel])
        gercek = maskeler[indis].astype(bool)
        pr = tahmin[yerel]
        tp = np.count_nonzero(gercek & pr)
        fp = np.count_nonzero(~gercek & pr)
        fn = np.count_nonzero(gercek & ~pr)
        dice = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
        renk = np.zeros((*gercek.shape, 4))
        renk[gercek & pr] = (0, 1, 0, .7)
        renk[pr & ~gercek] = (1, 0, 0, .7)
        renk[gercek & ~pr] = (0, .5, 1, .7)
        for ax in axs: ax.clear(); ax.axis('off')
        for ax, resim, baslik in zip(axs[:3], (goruntuler[indis], gercek, etiket[yerel]>0),
                                    ('MR', 'Gercek maske', 'Bolge seciminden once')):
            ax.imshow(resim, cmap='gray', vmin=0, vmax=1); ax.set_title(baslik)
        axs[3].imshow(goruntuler[indis], cmap='gray', vmin=0, vmax=1)
        axs[3].imshow(renk)
        axs[3].set_title(f'Secim sonrasi | kesit Dice={dice:.3f}')
        fig.suptitle(f'{args.hasta} | global indis {indis} | kural: {yeni_kural or "tek_bolge"}\n'
                     'YESIL: dogru tumor | KIRMIZI: fazla isaret | MAVI: kacirilan tumor')
        fig.canvas.draw_idle()
    slider.on_changed(ciz)
    ciz(baslangic)
    fig.savefig(args.cikti / f'{args.adim}_{args.hasta}.png', dpi=130)
    if args.grafiksiz:
        plt.close(fig)
    else:
        print('Grafikte alttaki cubugu hareket ettirerek kesitleri inceleyebilirsin.', flush=True)
        plt.show()


def calistir(args):
    bolge, komsu, plan, mevcut, egitim, dogrulama = ortam_hazirla(args.proje)
    args.cikti.mkdir(parents=True, exist_ok=True)
    secim_yolu = args.cikti / 'egitimden_sabitlenen_kural.json'
    if args.adim == 'secim':
        from sklearn.model_selection import GroupKFold
        kayitlar = kayitlari_oku(args.proje, bolge, komsu, plan, egitim, 'egitim')
        gruplar = np.array([r['patient'] for r in kayitlar])
        sayimlar = {k:[None]*len(kayitlar) for k in KURALLAR}
        for no, (fit, hold) in enumerate(GroupKFold(4).split(np.arange(len(kayitlar)), groups=gruplar), 1):
            assert set(gruplar[fit]).isdisjoint(gruplar[hold])
            print(f'Bolge secici tur {no}/4: egitim ve disarida tutulan hastalar ayri.', flush=True)
            model = bolge.train_quality_model([kayitlar[i] for i in fit], float(plan['selected_l2']))
            for i in hold:
                for kural in KURALLAR:
                    ids = bolge_sec(kayitlar[i], model, kural)
                    sayimlar[kural][i] = bolge.selected_counts(kayitlar[i], ids)
        sonuclar = {k:ozet(kayitlar, s, bolge, komsu)[0] for k,s in sayimlar.items()}
        tablo_yaz(sonuclar)
        temel = sonuclar['tek_bolge']
        # Yalniz ortalamayi buyutmek yetmez: kacirma ve duyarlilik da korunmali.
        uygun = [k for k,r in sonuclar.items() if
                 r['zero_overlap_patients'] <= temel['zero_overlap_patients'] and
                 r['mean_recall'] >= temel['mean_recall']-1e-12]
        en_iyi = max(uygun, key=lambda k:sonuclar[k]['mean_patient_dice'])
        if sonuclar[en_iyi]['mean_patient_dice'] <= temel['mean_patient_dice']+1e-8:
            en_iyi = 'tek_bolge'
        # Son modelin agirliklari ayni kalacak; yalniz kural seciliyor.
        sonuc = dict(secili=en_iyi, egitim_sonuclari=sonuclar,
                     kalite_modeli_sha256=sha256(args.proje/'ciktilar/17_bolge_secimi/bolge_kalitesi.npz'),
                     piksel_modeli_sha256=sha256(args.proje/'ciktilar/16_pca_bilgi_kontrolu/secili_model.npz'),
                     pixel_threshold=float(plan['pixel_threshold']),
                     validation_used_for_selection=False, test_used=False,
                     notlar='Bu 16 hasta ana egitim grubunun icindeki bolge-egitim hastalaridir. '
                            'Bu secim puani bagimsiz test sonucu degildir.')
        json_yaz(secim_yolu, sonuc)
        print('\nSabitlenen kural:', en_iyi, flush=True)
        print('Sonraki komut: ayni komutta --adim secim yerine --adim olc yaz.', flush=True)
        sonuc_paneli(args,sonuclar,'EGITIM HASTALARINDA KURAL KARSILASTIRMASI | Secilen: '+en_iyi)
        if not args.grafiksiz:
            import matplotlib.pyplot as plt
            plt.show()
        return
    yeni = None
    if args.adim == 'olc':
        if not secim_yolu.exists():
            raise FileNotFoundError('Once --adim secim komutunu calistir.')
        secim = json.loads(secim_yolu.read_text(encoding='utf-8'))
        if sha256(args.proje/'ciktilar/17_bolge_secimi/bolge_kalitesi.npz') != secim['kalite_modeli_sha256']:
            raise ValueError('Bolge modelinin kimligi degismis; eski secim dosyasi kullanilamaz.')
        if sha256(args.proje/'ciktilar/16_pca_bilgi_kontrolu/secili_model.npz') != secim['piksel_modeli_sha256']:
            raise ValueError('Piksel modelinin kimligi degismis; eski secim dosyasi kullanilamaz.')
        yeni = secim['secili']
    kayitlar = kayitlari_oku(args.proje, bolge, komsu, plan, dogrulama, 'dogrulama')
    sayimlar = [bolge.selected_counts(r, bolge_sec(r, mevcut, 'tek_bolge')) for r in kayitlar]
    temel, hastalar, toplamlar, puanlar = ozet(kayitlar, sayimlar, bolge, komsu)
    beklenen = json.loads((args.proje/'ciktilar/17_bolge_secimi/sonuc.json').read_text(encoding='utf-8'))['learned_selector']['mean_patient_dice']
    if abs(temel['mean_patient_dice']-beklenen) > 1e-10:
        raise ValueError('Mevcut sonucun aynisi elde edilemedi; yeni ayar denemeden once kontrol et.')
    tablo_yaz({'mevcut_tek_bolge':temel})
    if args.adim == 'kontrol':
        print(f'\n{len(hastalar)} dogrulama hastasi. Mevcut model yeniden dogrulandi.', flush=True)
        print('Bu adimda yeni model egitilmedi, yeni kural secilmedi. Test acilmadi.', flush=True)
        sonuc_paneli(args,{'mevcut_model':temel},'DOGRULAMA | MEVCUT MODEL',hastalar,puanlar)
    else:
        yeni_sayim = [bolge.selected_counts(r, bolge_sec(r, mevcut, yeni)) for r in kayitlar]
        yeni_sonuc, _, yeni_toplam, yeni_puan = ozet(kayitlar, yeni_sayim, bolge, komsu)
        tablo_yaz({yeni:yeni_sonuc})
        json_yaz(args.cikti/'dogrulama_sonucu.json', dict(mevcut=temel, yeni=yeni_sonuc,
                 kural=yeni, fark=yeni_sonuc['mean_patient_dice']-temel['mean_patient_dice'], test_used=False))
        with open(args.cikti/'hasta_karsilastirmasi.csv','w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['hasta','mevcut_dice','yeni_dice','tp','fp','fn'])
            for h,a,b,c in zip(hastalar,puanlar,yeni_puan,yeni_toplam): w.writerow([h,float(a),float(b),*c.tolist()])
        print('\nBu sonuc gelistirme dogrulamasidir. Eski model dosyalari degismedi.', flush=True)
        sonuc_paneli(args,{'mevcut_model':temel,'yeni_kural':yeni_sonuc},'DOGRULAMA | MEVCUT VE YENI',hastalar,puanlar,yeni_puan)
    grafikleri_goster(args, kayitlar, mevcut, bolge, komsu, yeni)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proje', type=Path, required=True, help='Mevcut PCA_MR klasoru')
    parser.add_argument('--adim', choices=('kontrol','secim','olc'), default='kontrol')
    parser.add_argument('--hasta', default='TCGA_CS_6188', help='Sadece gosterilecek hasta; modeli etkilemez.')
    parser.add_argument('--cikti', type=Path, default=Path(__file__).resolve().parent/'ciktilar/20_bolge_deneyi')
    parser.add_argument('--grafiksiz', action='store_true', help='Pencere acma; PNG yine kaydedilir.')
    with threadpool_limits(limits=1):
        calistir(parser.parse_args())
