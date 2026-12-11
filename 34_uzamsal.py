"""PCA/lojistik olasiliklarinda uzamsal kurallari tam egitim hacminde sec."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
from matplotlib import pyplot as plt

exp33=importlib.import_module('33_esik')
exp32=exp33.exp32
CONNECT=np.ones((3,3,3),dtype=bool)
PLANE=ndi.generate_binary_structure(2,2)[None]


def filters(seed, p, threshold, method):
    raw = p>=threshold
    if method == 'smooth':
        raw = ndi.gaussian_filter(p,(.65,1.4,1.4))>=threshold
    elif method in ('open','open_fill'):
        # Ince baglantilari ayir. Saglam cekirdegi secip kenarini iki piksel geri ver.
        core=ndi.binary_erosion(raw,structure=PLANE,iterations=2)
        if core.any():
            core=exp32.old.clean(core,seed)
            raw=ndi.binary_dilation(core,structure=PLANE,iterations=2)&raw
        if method=='open_fill':
            raw=np.stack([ndi.binary_fill_holes(frame) for frame in raw])
    elif method == 'fill':
        raw=np.stack([ndi.binary_fill_holes(frame) for frame in raw])
    return exp32.old.clean(raw,seed)


def extract(image,prob,seed,predict):
    pos,f=exp32.features(image,prob,seed)
    if f is None:
        return (slice(0,1),)*3,np.zeros((1,1,1),'f')
    box=tuple(slice(max(0, int(p.min())-4),min(n,int(p.max())+5))
              for p,n in zip(pos,seed.shape))
    p=np.zeros(tuple(s.stop-s.start for s in box),'f')
    for start in range(0,len(f),32000):
        block=slice(start,start+32000)
        p[tuple(a[block]-s.start for a,s in zip(pos,box))]=predict(f[block])
    return box,p


def main(args):
    out=args.cikti
    out.mkdir(exist_ok=True,parents=True)
    records, rows=exp32.prepare(args.proje,args.onceki/'maps',args.folds)
    folds=json.loads((args.folds/'deney_plani.json').read_text())['folds']
    X,Y=exp32.old.arrays(args.proje,'train')
    configs=[(filter_name,t) for filter_name in ('raw','smooth','open','fill','open_fill')
             for t in (.25,.30,.35,.40,.45)]
    training={k:{} for k in configs}
    check=out/'egitim_secimi.json'
    if not check.exists():
        for i, fold in enumerate(folds):
            checkpoint=out/f'egitim_turu_{i+1}.json'
            if checkpoint.exists():
                previous=json.loads(checkpoint.read_text(encoding='utf-8'))
                for config,patients in zip(configs,previous,strict=True):
                    training[config].update({name:np.asarray(value) for name,value in patients.items()})
                continue
            fold_training={config:{} for config in configs}
            model=exp33.fit_model([r for r in rows if r[0] not in fold],1)
            predict=exp33.predictor(model)
            for patient,_,ids,path in records:
                if patient not in fold:
                    continue
                with np.load(path) as saved:
                    prob=saved['prob'].astype('f')/255
                seed=exp32.main_seed(prob)
                box,p=extract(X[ids],prob,seed,predict)
                gt=Y[ids].astype(bool)
                ref_count=gt.sum()
                truth=gt[box]
                for config in configs:
                    method,t=config
                    pr=filters(seed[box],p,t,method)
                    tp=np.count_nonzero(pr&truth)
                    fold_training[config].setdefault(patient,np.zeros(3,dtype=int))[:] += (tp,pr.sum()-tp,ref_count-tp)
            saved=[{name:value.tolist() for name,value in fold_training[config].items()} for config in configs]
            pending=checkpoint.with_suffix('.tmp')
            pending.write_text(json.dumps(saved),encoding='utf-8')
            pending.replace(checkpoint)
            for config in configs:
                training[config].update(fold_training[config])
            print('Egitim turu',i+1,'tamamlandi.',flush=True)
        values={k:exp32.metrics(list(v.values())).mean(axis=0) for k,v in training.items()}
        def score(k):
            d,r,p=values[k]
            return .75*d+.25*min(r,p)
        method,t=max(configs,key=score)
        check.write_text(json.dumps(dict(method=method,threshold=t,
                                         training_metrics=values[method,t].tolist()),indent=2),encoding='utf-8')
    selection=json.loads(check.read_text(encoding='utf-8'))
    method,t=selection['method'],selection['threshold']
    print('Egitimden secilen:',selection,flush=True)
    saved=joblib.load(args.onceki/'sinir_modeli.joblib')
    assert not saved['kernel']
    predict=exp33.predictor(saved['model'])
    region,adj,plan,quality,_,val=exp32.base.ortam_hazirla(args.proje)
    known=exp32.base.kayitlari_oku(args.proje,region,adj,plan,val,'dogrulama')
    seeds={tuple(r['indices']):r for r in known}
    X,Y=exp32.old.arrays(args.proje,'val')
    totals={}
    overlays={}
    for patient,_,ids,path in exp32.maps.patient_maps(args.proje,args.folds,args.onceki/'maps',splits=('val',)):
        seed=exp32.old.seed_mask(seeds[tuple(ids)],quality)
        with np.load(path) as saved_map:
            prob=saved_map['prob'].astype('f')/255
        im=X[ids]
        gt=Y[ids].astype(bool)
        box,p=extract(im,prob,seed,predict)
        pr=np.zeros_like(seed)
        pr[box]=filters(seed[box],p,t,method)
        totals.setdefault(patient,np.zeros(3,dtype=int))[:] += exp32.counts(pr,gt)
        k=int(np.argmax(gt.sum(axis=(1,2))))
        if patient not in overlays or gt[k].sum()>overlays[patient][1].sum():
            overlays[patient]=(im[k],gt[k],pr[k])
        print('Dogrulama:',patient,flush=True)
    names=sorted(totals)
    values=exp32.metrics([totals[n] for n in names])
    with (out/'hasta_sonuclari.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['hasta','dice','duyarlilik','kesinlik','tp','fp','fn'])
        writer.writerows([n,*v,*totals[n]] for n,v in zip(names,values))
    print('Dice, duyarlilik, kesinlik:',values.mean(axis=0),flush=True)
    fig,axes=plt.subplots(4,4,figsize=(12,12),layout='constrained')
    for ax,n,v in zip(axes.ravel(),names,values):
        im,gt,pr=overlays[n]
        ax.imshow(im,cmap='gray',vmin=0,vmax=1)
        color=np.zeros((*gt.shape,4))
        color[gt & pr]=[.1,.85,.3,.55]
        color[~gt & pr]=[1,.22,.12,.75]
        color[gt & ~pr]=[.1,.55,1,.85]
        ax.imshow(color)
        ax.set_title(n.replace('TCGA_','')+' | Dice %.3f'%v[0])
        ax.axis('off')
    fig.suptitle('16 doğrulama hastası | Gerçek maskenin en geniş olduğu kesit\nYeşil: örtüşme   Kırmızı: fazla işaret   Mavi: kaçırılan bölge')
    fig.savefig(out/'mr_karsilastirma.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--onceki',type=Path,default=Path('ciktilar/32_hasta'))
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/34_uzamsal'))
    with threadpool_limits(2):
        main(parser.parse_args())
