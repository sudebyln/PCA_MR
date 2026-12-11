"""PCA + lojistik regresyon ile secilen bolgenin sinirini MR uzerinden duzelt."""
import argparse
import csv
import importlib
from pathlib import Path

from sklearn.base import clone
import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

base = importlib.import_module("20_bolge_deneyi")


def features(image, seed):
    points = np.where(seed)
    if not len(points[0]):
        return (), None
    margin = (5, 24, 24)
    crop = tuple(slice(max(0, a.min()-m), min(n, a.max()+m+1))
                 for a, m, n in zip(points, margin, seed.shape))
    mask = seed[crop]
    vol = image[crop].astype(np.float32)
    spacing = (4, 1, 1)
    outside = ndi.distance_transform_edt(~mask, sampling=spacing)
    inside = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1,1:-1,1:-1]
    idx = np.where(outside <= 18)
    pos = tuple(a+s.start for a, s in zip(idx, crop))
    signed = (inside-outside)[idx]
    raw = vol[idx]
    center = np.median(vol[mask])
    scale = max(.04, np.percentile(vol[mask],75)-np.percentile(vol[mask],25))
    relative = (raw-center)/scale
    cols = [raw, relative, abs(relative), signed, np.clip(signed,-5,5),
            np.log1p(np.maximum(signed,0)), np.log1p(np.maximum(-signed,0)),
            relative*np.clip(signed,-10,10)]
    for size in (3,9,21):
        avg = ndi.uniform_filter(vol, size=(1,size,size))
        var = ndi.uniform_filter(vol*vol, size=(1,size,size))-avg*avg
        local = avg[idx]
        cols.extend([local, raw-local, (local-center)/scale, np.sqrt(np.maximum(0,var[idx]))])
    for sigma in ((.8,2,2),(1.5,5,5),(2,10,10)):
        cols.append(ndi.gaussian_filter(mask.astype(np.float32),sigma)[idx])
    # Baslangic bolgesinin boyutuna gore mutlak ve goreli uzakligi birlikte kullan.
    radius = max(1., np.sqrt(mask.sum(axis=(1,2)).max()/np.pi))
    size = np.log(radius)
    slice_area = mask.sum(axis=(1,2))
    local_radius = np.sqrt(slice_area[idx[0]]/np.pi)
    relative_distance = signed/radius
    cols.extend([np.full_like(raw,size), relative_distance, local_radius/radius,
                 size*relative, size*signed, relative_distance*relative])
    return pos, np.column_stack(cols).astype(np.float32)


def seed_mask(record, selector):
    with np.load(record['_labels_path']) as z:
        return np.isin(z['labels'], base.bolge_sec(record,selector,'tek_bolge'))


def arrays(project, split):
    return [np.load(project/'veri_hazir'/f'{key}_{split}.npy', mmap_mode='r') for key in ('X','y')]


def blur(prob,sigma):
    return ndi.gaussian_filter(prob,(sigma/4,sigma,sigma),mode='constant') if sigma else prob


def clean(raw,seed):
    labels,n=ndi.label(raw,structure=np.ones((3,3,3)))
    if not n:
        return raw
    overlap=np.bincount(labels[seed],minlength=n+1)
    overlap[0]=0
    if not overlap.any():
        return raw
    return labels==overlap.argmax()


def run(args):
    region, neighbor, plan, final_selector, train, val = base.ortam_hazirla(args.proje)
    records = base.kayitlari_oku(args.proje,region,neighbor,plan,train,'egitim')
    X,y = arrays(args.proje,'train')
    rng = np.random.default_rng(42)
    rows, targets, weights, reference_sizes, seed_hits, patients = [], [], [], [], [], []
    original = []
    groups = [r['patient'] for r in records]
    for fit, held in GroupKFold(4).split(records,groups=groups):
        selector = region.train_quality_model([records[i] for i in fit],float(plan['selected_l2']))
        for i in held:
            r = records[i]
            seed = seed_mask(r,selector)
            initial = seed
            for radius in (0, -3, 3):
                if radius:
                    operation = ndi.binary_erosion if radius < 0 else ndi.binary_dilation
                    seed = operation(initial, structure=np.ones((1,3,3)), iterations=abs(radius))
                else:
                    seed = initial
                pos, feat = features(X[r['indices']],seed)
                if feat is None:
                    continue
                keep = rng.choice(len(feat),min(len(feat),6000),replace=False)
                rows.append(feat[keep])
                truth = y[r['indices']].astype(bool)
                targets.append(truth[pos][keep])
                weights.append(len(feat)/len(keep))
                reference_sizes.append(truth.sum())
                seed_hits.append(np.count_nonzero(seed & truth))
                patients.append(r['patient'])
                original.append(radius == 0)
    model = make_pipeline(StandardScaler(), PCA(n_components=.999,svd_solver='full'),
                          LogisticRegression(C=.1,max_iter=500))
    # Kurali egitim hastalarinda, tam kesitler uzerinde sec.
    person = np.asarray(patients)
    candidates = [(sigma, connected, cutoff) for sigma in (0., 1.5, 3.)
                  for connected in (False, True) for cutoff in (.25,.3,.35,.4,.45,.5)]
    scores = {c:{} for c in candidates}
    def fit_balanced(estimator, subset):
        # Her bolgede ornekleme olasiligi ile gercek tumor hacmini birlikte hesaba kat.
        sample_weights = np.concatenate([
            np.full(len(rows[i]),weights[i]/max(1,reference_sizes[i])) for i in subset])
        sample_weights = np.sqrt(sample_weights)
        sample_weights /= sample_weights.mean()
        return estimator.fit(np.concatenate([rows[i] for i in subset]),
                             np.concatenate([targets[i] for i in subset]),
                             logisticregression__sample_weight=sample_weights)
    for fit, held in GroupKFold(4).split(records,groups=groups):
        train_ids = [groups[i] for i in fit]
        selected = np.flatnonzero(np.isin(person,train_ids))
        inner = fit_balanced(clone(model),selected)
        selector = region.train_quality_model([records[i] for i in fit],float(plan['selected_l2']))
        for i in held:
            r=records[i]
            seed=seed_mask(r,selector)
            pos,feat=features(X[r['indices']],seed)
            prob=np.zeros(seed.shape,np.float32)
            if feat is not None:
                prob[pos]=inner.predict_proba(feat)[:,1]
            truth=y[r['indices']].astype(bool)
            loc=ndi.find_objects((prob>0).astype(np.uint8))
            roi=loc[0] if loc else tuple(slice(None) for _ in seed.shape)
            for sigma in (0.,1.5,3.):
                smooth=blur(prob[roi],sigma)
                for cutoff in (.25,.3,.35,.4,.45,.5):
                    raw=smooth>=cutoff
                    for conn in (False,True):
                        mask=clean(raw,seed[roi]) if conn else raw
                        key=(sigma,conn,cutoff)
                        count=scores[key].setdefault(r['patient'],np.zeros(2))
                        count += (2*np.count_nonzero(mask & truth[roi]),mask.sum()+truth.sum())
    def average(key):
        return np.mean([a/max(1,b) for a,b in scores[key].values()])
    sigma,connected,threshold=max(candidates,key=average)
    print('Egitimden secilen sigma, baglanti, esik:',sigma,connected,threshold,flush=True)
    fit_balanced(model,range(len(rows)))
    args.cikti.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=model,threshold=threshold,sigma=sigma,connected=connected),args.cikti/'sinir_modeli.joblib')
    print('Sinir modeli egitildi. Dogrulama basliyor.',flush=True)
    X,y = arrays(args.proje,'val')
    records = base.kayitlari_oku(args.proje,region,neighbor,plan,val,'dogrulama')
    counts = {}
    for r in records:
        ix = r['indices']
        seed = seed_mask(r,final_selector)
        pos, feat = features(X[ix],seed)
        pred = np.zeros_like(seed)
        if feat is not None:
            prob=np.zeros(seed.shape,np.float32)
            prob[pos]=model.predict_proba(feat)[:,1]
            roi=ndi.find_objects((prob>0).astype(np.uint8))[0]
            raw=blur(prob[roi],sigma)>=threshold
            pred[roi]=clean(raw,seed[roi]) if connected else raw
        truth = y[ix].astype(bool)
        total = counts.setdefault(r['patient'],np.zeros((2,3),dtype=int))
        for k,mask in enumerate((seed,pred)):
            total[k] += (np.count_nonzero(mask & truth), np.count_nonzero(mask & ~truth),
                         np.count_nonzero(~mask & truth))
    names = sorted(counts)
    tp,fp,fn = np.stack([counts[n] for n in names]).T
    dice = 2*tp/np.maximum(1,2*tp+fp+fn)
    recall = tp/np.maximum(1,tp+fn)
    precision = tp/np.maximum(1,tp+fp)
    assert np.isclose(dice[0].mean(),.7188494709239389)
    with (args.cikti/'hasta_sonuclari.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['hasta','eski_dice','yeni_dice','yeni_duyarlilik','yeni_kesinlik','yeni_tp','yeni_fp','yeni_fn'])
        w.writerows(zip(names,*dice,recall[1],precision[1],tp[1],fp[1],fn[1]))
    results = {name:dict(mean_patient_dice=dice[i].mean(),mean_recall=recall[i].mean(),
                         mean_precision=precision[i].mean(),zero_overlap_patients=int(sum(tp[i]==0)))
               for i,name in enumerate(('mevcut','sinir_modeli'))}
    base.tablo_yaz(results)
    print('Iyilesen hasta:',int(sum(dice[1]>dice[0])),'/ ',len(names))
    args.adim='sinir'
    base.sonuc_paneli(args,results,'Gelistirme dogrulamasi | PCA ve lojistik regresyon',names,*dice)
    if not args.grafiksiz:
        plt.show()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/31_orta_agirlik'))
    parser.add_argument('--grafiksiz',action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args())

