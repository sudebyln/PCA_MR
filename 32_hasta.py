"""PCA + lojistik sinir modelini egitir ve hasta basina gercek/tahmin maskesini karsilastirir."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

maps = importlib.import_module('32_harita')
old = maps.boundary
base = maps.base


def main_seed(prob):
    labels,n=ndi.label(prob>=.85,structure=np.ones((3,3,3)))
    if not n:
        return labels>0
    sizes=np.bincount(labels.ravel())
    sizes[0]=0
    return labels==sizes.argmax()


def features(image,prob,seed):
    pos,f=old.features(image,seed)
    if f is None:
        return pos,f
    z,y,x=pos
    cols=[f,prob[pos]]
    brain=image>.04
    for sigma in ((.7,2,2),(1,5,5),(2,12,12)):
        local=ndi.gaussian_filter(image,sigma)
        smooth=ndi.gaussian_filter(prob,sigma)
        support=ndi.gaussian_filter(seed.astype('f'),sigma)
        numerator=ndi.gaussian_filter(image*seed,sigma)
        seed_mean=np.where(support>.01,numerator/np.maximum(support,.01),np.median(image[seed]))
        cols.extend([smooth[pos],(local-seed_mean)[pos],local[pos]-local[z,y,255-x],
                     smooth[pos]-smooth[z,y,255-x]])
    # Her cekimde parlaklik araligi degisebilir. Doku yuzdelikleri yalniz MR'dan gelir.
    tissue=image[brain]
    center,upper=np.percentile(tissue,[50,90]) if len(tissue) else (0.,1.)
    scale=max(.04,upper-center)
    volume_mean=ndi.gaussian_filter(image,(.8,3,3))
    cols.extend([(volume_mean[pos]-center)/scale,
                 (volume_mean[pos]-volume_mean[z,y,255-x])/scale])
    for width in (9,27):
        local=ndi.uniform_filter(image,size=(3,width,width))
        local2=ndi.uniform_filter(image*image,size=(3,width,width))
        std=np.sqrt(np.maximum(0., local2[pos]-local[pos]**2))
        cols.extend([(local[pos]-center)/scale,std/scale,
                     (volume_mean[pos]-local[pos])/np.maximum(.02,std)])
    # Uzakligi sadece sabit piksel olceginde degil kesit bazinda da ver.
    areas=seed.sum(axis=(1,2))
    scale=np.sqrt(max(1,areas.max())/np.pi)
    cz,cy,cx=ndi.center_of_mass(seed)
    cols.extend([np.hypot(y-cy,x-cx)/scale,abs(z-cz)/max(1,np.sqrt(np.var(np.where(seed)[0]))),
                 brain[pos].astype(float)])
    return pos,np.column_stack(cols).astype('f')


def create_model(kernel):
    steps=[StandardScaler(),PCA(n_components=.995,svd_solver='full')]
    if kernel:
        steps.append(FeatureUnion([('linear',FunctionTransformer()),
            ('rbf',Nystroem(gamma=.025,n_components=180,random_state=42))]))
    steps.extend([StandardScaler(),LogisticRegression(C=.08,max_iter=800)])
    return make_pipeline(*steps)


def counts(pred,ref):
    return [np.count_nonzero(pred & ref),np.count_nonzero(pred & ~ref),np.count_nonzero(~pred & ref)]


def metrics(c):
    t,p,n=np.asarray(c).T
    return np.array([2*t/np.maximum(1,2*t+p+n),t/np.maximum(1,t+n),t/np.maximum(1,t+p)]).T


def prepare(project,cache,foldroot,existing_only=False):
    records=list(maps.patient_maps(project,foldroot,cache,existing_only,splits=('train',)))
    rows=[]

    X,Y=old.arrays(project,'train')
    for patient,split,ids,path in records:
        if split!='train':
            continue
        sample_file=cache.parent/'samples'/(path.stem+'_v1.npz')
        sample_file.parent.mkdir(exist_ok=True)
        if sample_file.exists():
            with np.load(sample_file) as saved:
                rows.append((patient,saved['f'],saved['y'],int(saved['size']),int(saved['ref'])))
            continue
        rng=np.random.default_rng(83291+int(ids[0]))
        with np.load(path) as a:
            prob=a['prob'].astype('f')/255
        seed=main_seed(prob)
        pos,f=features(X[ids],prob,seed)
        ref=Y[ids].astype(bool)
        if f is None:
            rows.append((patient,None,None,0,ref.sum()))
            continue
        take=rng.choice(len(f),min(4000,len(f)),replace=False)
        sampled=f[take]
        labels=ref[pos][take]
        np.savez_compressed(sample_file,f=sampled,y=labels,size=len(f),ref=ref.sum())
        rows.append((patient,sampled,labels,len(f),ref.sum()))
    return records,rows


def fit(rows,kernel):
    avail=[r for r in rows if r[1] is not None]
    x=np.concatenate([r[1] for r in avail])
    y=np.concatenate([r[2] for r in avail])
    w=np.concatenate([np.full(len(r[2]),np.sqrt(r[3]/max(1,r[4]))) for r in avail])
    model=create_model(kernel)
    model.fit(x,y,logisticregression__sample_weight=w/w.mean())
    return model


def select(rows,folds):
    best=None
    for kernel in (False,True):
        decisions={}
        for fold in folds:
            model=fit([r for r in rows if r[0] not in fold],kernel)
            for patient,f,y,size,ref in rows:
                if patient not in fold:
                    continue
                probs=model.predict_proba(f)[:,1] if f is not None else np.array([])
                for cutoff in (.2,.25,.3,.35,.4,.45,.5,.55,.6):
                    pr=probs>=cutoff
                    w=size/max(1,len(pr))
                    tp=min(ref,w*np.sum(pr & y)) if len(pr) else 0
                    total=decisions.setdefault(cutoff,{}).setdefault(patient,np.zeros(3))
                    total += (tp,w*pr.sum()-tp,ref-tp)
        for cutoff,c in decisions.items():
            d,r,p=metrics(list(c.values())).mean(axis=0)
            score=d-.25*abs(r-p)
            candidate=(score,kernel,cutoff)
            if best is None or score>best[0]:
                best=candidate
        print('Egitim modeli kontrol edildi:',kernel,flush=True)
    return best[1:]


def compare(args):
    cache=args.cikti/'maps'
    cache.mkdir(parents=True,exist_ok=True)
    records,rows=prepare(args.proje,cache,args.folds)
    folds=json.loads((args.folds/'deney_plani.json').read_text())['folds']
    kernel,threshold=select(rows,folds)
    model=fit(rows,kernel)
    joblib.dump(dict(model=model,threshold=threshold,kernel=kernel),args.cikti/'sinir_modeli.joblib')
    print('Egitimden secildi:',kernel,threshold,flush=True)
    region,adj,plan,quality,_,val=base.ortam_hazirla(args.proje)
    known=base.kayitlari_oku(args.proje,region,adj,plan,val,'dogrulama')
    seeds={tuple(r['indices']):r for r in known}
    X,Y=old.arrays(args.proje,'val')
    sums={}
    images={}
    for patient,split,ids,path in maps.patient_maps(args.proje,args.folds,cache,splits=('val',)):
        if split!='val':
            continue
        seed=old.seed_mask(seeds[tuple(ids)],quality)
        with np.load(path) as a:
            prob=a['prob'].astype('f')/255
        pos,f=features(X[ids],prob,seed)
        ref=Y[ids].astype(bool)
        mask=np.zeros_like(seed)
        if f is not None:
            for start in range(0,len(f),16384):
                part=slice(start,start+16384)
                mask[tuple(v[part] for v in pos)]=model.predict_proba(f[part])[:,1]>=threshold
            mask=old.clean(mask,seed)
        sums.setdefault(patient,np.zeros(3,dtype=int))[:] += counts(mask,ref)
        s=int(np.argmax(ref.sum(axis=(1,2))))
        if patient not in images or images[patient][0]<ref[s].sum():
            images[patient]=(ref[s].sum(),X[ids[s]],ref[s],mask[s])
    names=sorted(sums)
    values=metrics([sums[n] for n in names])
    print('Dice, duyarlilik, kesinlik:',values.mean(axis=0),flush=True)
    with (args.cikti/'hasta_sonuclari.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out)
        w.writerow(['hasta','dice','duyarlilik','kesinlik','tp','fp','fn'])
        for n,v in zip(names,values):
            w.writerow([n,*v,*sums[n]])
    fig,axes=plt.subplots(4,4,figsize=(12,12),layout='constrained')
    for ax,n,v in zip(axes.ravel(),names,values):
        _,img,gt,pr=images[n]
        ax.imshow(img,cmap='gray',vmin=0,vmax=1)
        color=np.zeros((*gt.shape,4))
        color[gt & pr]=[.1,.85,.3,.55]
        color[~gt & pr]=[1,.22,.12,.75]
        color[gt & ~pr]=[.1,.55,1,.85]
        ax.imshow(color)
        ax.set_title(n.replace('TCGA_','')+' | hasta Dice %.3f'%v[0])
        ax.axis('off')
    fig.suptitle('Gerçek maskenin en geniş olduğu kesit | 16 doğrulama hastası\nYeşil: örtüşme     Kırmızı: fazla işaret     Mavi: kaçırılan bölge')
    fig.savefig(args.cikti/'mr_karsilastirma.png',dpi=130)
    if not args.grafiksiz:
        plt.show()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/32_hasta'))
    parser.add_argument('--grafiksiz',action='store_true')
    with threadpool_limits(1):
        compare(parser.parse_args())
