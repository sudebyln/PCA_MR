"""Egitim hastalarinda secilen PCA/lojistik model ve boyuta duyarli esik."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

exp32 = importlib.import_module('32_hasta')


def fit_model(rows, degree):
    valid = [r for r in rows if r[1] is not None]
    x = np.concatenate([r[1] for r in valid])
    y = np.concatenate([r[2] for r in valid])
    weights = np.concatenate([np.full(len(r[2]), np.sqrt(r[3]/max(1,r[4])))
                              for r in valid])
    pca = PCA(n_components=.995, svd_solver='full')
    if degree == 1:
        model = make_pipeline(StandardScaler(), pca, StandardScaler(),
                              LogisticRegression(C=.08, max_iter=700))
    else:
        model = make_pipeline(StandardScaler(), PCA(n_components=16, svd_solver='full'),
                              StandardScaler(), PolynomialFeatures(2, include_bias=False),
                              StandardScaler(), LogisticRegression(C=.015, max_iter=700))
    return model.fit(x,y,logisticregression__sample_weight=weights/weights.mean())


def predictor(model):
    """Lojistik skoru icin sabit PCA ve polinom islemlerini birlestir."""
    scale, pca, zscale = (step for _,step in model.steps[:3])
    transform = pca.components_.T / (scale.scale_[:,None] * zscale.scale_[None,:])
    offset = ((-scale.mean_/scale.scale_-pca.mean_)@pca.components_.T-zscale.mean_)/zscale.scale_
    logistic = model.steps[-1][1]
    w = logistic.coef_[0]
    intercept = logistic.intercept_[0]
    if len(model.steps) == 4:
        linear = (transform@w).astype('f')
        bias = float(offset@w+intercept)
        return lambda x: expit(x@linear+bias)
    poly, final = (step for _,step in model.steps[3:5])
    weights = w/final.scale_
    intercept -= final.mean_@weights
    n = len(offset)
    q = np.zeros((n,n))
    r,c = np.triu_indices(n)
    q[r,c] = weights[n:]
    transform,offset,q,linear = [v.astype('f') for v in (transform,offset,q,weights[:n])]
    def predict(x):
        z = x@transform+offset
        return expit(z@linear+np.sum((z@q)*z,axis=1)+intercept)
    return predict


def cutoff_for(params, size, pivot):
    cutoff, slope = params
    return np.clip(cutoff + slope*np.log(max(1,size)/pivot), .12, .75)


def main(args):
    repo = args.onceki
    args.cikti.mkdir(parents=True,exist_ok=True)
    records, rows = exp32.prepare(args.proje,repo/'maps',args.folds)
    folds = json.loads((args.folds/'deney_plani.json').read_text())['folds']
    sizes = {}
    for patient, _, _, path in records:
        with np.load(path) as saved:
            seed = exp32.main_seed(saved['prob'].astype('f')/255)
        sizes[patient] = int(seed.sum())
    options = [(c,s) for c in (.25,.30,.35,.40,.45,.50) for s in (0.,-.07,.07)]
    choices = []
    for degree in (1,2):
        results = {option:[] for option in options}
        for fold in folds:
            learning = [r for r in rows if r[0] not in fold]
            pivot = np.median([sizes[r[0]] for r in learning])
            model = fit_model(learning,degree)
            predict = predictor(model)
            for patient, f, y, area, reference in rows:
                if patient not in fold:
                    continue
                p = predict(f) if f is not None else np.array([])
                if f is not None:
                    assert np.allclose(p[:16],model.predict_proba(f[:16])[:,1],atol=1e-5)
                mass = area/max(1,len(p))
                for option in options:
                    pr = p>=cutoff_for(option,sizes[patient],pivot)
                    tp = min(reference,mass*np.count_nonzero(pr & y)) if f is not None else 0
                    results[option].append((tp,mass*pr.sum()-tp,reference-tp))
            print(f'Derece {degree}, egitim turu tamamlandi.',flush=True)
        for option, stat in results.items():
            dice,recall,precision = exp32.metrics(stat).mean(axis=0)
            score = .75*dice+.25*min(recall,precision)
            choices.append((score,degree,option,(dice,recall,precision)))
    score,degree,option,training_metrics = max(choices,key=lambda row:row[0])
    pivot = float(np.median(list(sizes.values())))
    print('Egitimden secim:',degree,option,training_metrics,flush=True)
    model = fit_model(rows,degree)
    predict = predictor(model)
    joblib.dump(dict(model=model,degree=degree,threshold=option,pivot=pivot),args.cikti/'model.joblib')
    region,adj,plan,quality,_,val=exp32.base.ortam_hazirla(args.proje)
    known=exp32.base.kayitlari_oku(args.proje,region,adj,plan,val,'dogrulama')
    seeds={tuple(r['indices']):r for r in known}
    X,Y=exp32.old.arrays(args.proje,'val')
    totals={}
    for patient,_,ids,path in exp32.maps.patient_maps(args.proje,args.folds,repo/'maps',splits=('val',)):
        seed=exp32.old.seed_mask(seeds[tuple(ids)],quality)
        with np.load(path) as a:
            prob=a['prob'].astype('f')/255
        pos,f=exp32.features(X[ids],prob,seed)
        mask=np.zeros_like(seed)
        if f is not None:
            cutoff=cutoff_for(option,int(seed.sum()),pivot)
            for start in range(0,len(f),16384):
                part=slice(start,start+16384)
                mask[tuple(v[part] for v in pos)]=predict(f[part])>=cutoff
            mask=exp32.old.clean(mask,seed)
        counts=exp32.counts(mask,Y[ids].astype(bool))
        totals.setdefault(patient,np.zeros(3,dtype=int))[:] += counts
        print(patient,np.round(exp32.metrics([counts])[0],4),flush=True)
    names=sorted(totals)
    values=exp32.metrics([totals[n] for n in names])
    with (args.cikti/'hasta_sonuclari.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['hasta','dice','duyarlilik','kesinlik','tp','fp','fn'])
        writer.writerows([n,*v,*totals[n]] for n,v in zip(names,values))
    print('Dice, duyarlilik, kesinlik:',values.mean(axis=0),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--onceki',type=Path,default=Path('ciktilar/32_hasta'))
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/33_esik'))
    with threadpool_limits(2):
        main(parser.parse_args())
