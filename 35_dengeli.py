"""Train patient-grouped PCA/logistic candidates and select a balanced mask rule."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt

spatial = importlib.import_module('34_uzamsal')
experiment = spatial.exp32
base = experiment.base

WEIGHTS = ((.5, .5), (.7, .5), (.5, .8), (.7, .8), (.5, .2))


def fit(rows, spec):
    volume_power, foreground_power = spec
    valid = [row for row in rows if row[1] is not None]
    features = np.concatenate([row[1] for row in valid])
    labels = np.concatenate([row[2] for row in valid])
    weights = []
    for _, _, target, size, reference in valid:
        fraction = np.clip(target.mean(), .008, .92)
        foreground = (reference / max(1, size*fraction))**foreground_power
        weight = (size/max(1,reference))**volume_power
        weights.append(weight*np.where(target,np.clip(foreground,.5,2),1.))
    weights = np.concatenate(weights)
    model = make_pipeline(StandardScaler(), PCA(n_components=.995,svd_solver='full'),
                          StandardScaler(), LogisticRegression(C=.08,max_iter=800))
    model.fit(features, labels, logisticregression__sample_weight=weights/weights.mean())
    return model


def metric_summary(counts):
    values = experiment.metrics(list(counts.values()))
    return values.mean(axis=0)


def rank(result):
    dice, recall, precision = result
    return .55*dice + .45*min(recall,precision)


def pick_models(rows, folds):
    results = []
    for spec in WEIGHTS:
        scores = {cutoff:{} for cutoff in np.arange(.25,.61,.025)}
        for held in folds:
            model = fit([r for r in rows if r[0] not in held],spec)
            predict = spatial.exp33.predictor(model)
            for patient, features, target, size, reference in rows:
                if patient not in held:
                    continue
                probability = predict(features) if features is not None else np.array([])
                for cutoff, totals in scores.items():
                    mask = probability >= cutoff
                    weight = size/max(1,len(mask))
                    tp = min(reference,weight*np.count_nonzero(mask & target)) if len(mask) else 0
                    totals.setdefault(patient,np.zeros(3))[:] += (tp,weight*mask.sum()-tp,reference-tp)
        best = max((rank(metric_summary(c)),float(t)) for t,c in scores.items())
        results.append((best[0],spec,best[1]))
        print('Hasta katlarinda agirlik:', spec, 'puan:', round(best[0],4),flush=True)
    return sorted(results,reverse=True)[:2]


def mask_for(seed, probability, cutoff, rule):
    if rule == 'smooth':
        probability = ndi.gaussian_filter(probability,(.65,1.4,1.4))
    mask = experiment.old.clean(probability>=cutoff,seed)
    if rule in ('fill','smooth'):
        mask = np.stack([ndi.binary_fill_holes(frame) for frame in mask])
    return mask


def exact_selection(args, candidate_models, records, rows, folds):
    images, references = experiment.old.arrays(args.proje,'train')
    configs = [(spec,round(t+delta,3),rule) for _,spec,t in candidate_models
               for delta in (-.04,0.,.04) for rule in ('fill','smooth')]
    scores = {config:{} for config in configs}
    for no, held in enumerate(folds):
        checkpoint = args.cikti/f'kat_{no+1}.json'
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
            for config, patients in zip(configs,saved,strict=True):
                scores[config].update({k:np.asarray(v) for k,v in patients.items()})
            continue
        training = [r for r in rows if r[0] not in held]
        predictors = {spec:spatial.exp33.predictor(fit(training,spec))
                      for _,spec,_ in candidate_models}
        local_counts = {config:{} for config in configs}
        for patient,_,ids,path in records:
            if patient not in held:
                continue
            with np.load(path) as data:
                prob = data['prob'].astype('f')/255
            seed = experiment.main_seed(prob)
            image = images[ids]
            truth = references[ids].astype(bool)
            pos, features = experiment.features(image,prob,seed)
            if features is None:
                for config in configs:
                    local_counts[config].setdefault(patient,np.zeros(3,dtype=int))[2] += truth.sum()
                continue
            box = tuple(slice(max(0,int(k.min())-4),min(n,int(k.max())+5))
                        for k,n in zip(pos,seed.shape))
            local_pos = tuple(k-s.start for k,s in zip(pos,box))
            for spec, predict in predictors.items():
                corrected = np.zeros(seed[box].shape,'f')
                corrected[local_pos] = predict(features)
                for config in configs:
                    chosen,cutoff,rule = config
                    if chosen != spec:
                        continue
                    pred = mask_for(seed[box],corrected,cutoff,rule)
                    tp = np.count_nonzero(truth[box]&pred)
                    local_counts[config].setdefault(patient,np.zeros(3,dtype=int))[:] += (
                        tp,pred.sum()-tp,truth.sum()-tp)
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(json.dumps([{p:v.tolist() for p,v in local_counts[c].items()}
                                         for c in configs]),encoding='utf-8')
        temporary.replace(checkpoint)
        for config in configs:
            scores[config].update(local_counts[config])
        print('Tam hacim katı',no+1,'tamamlandı.',flush=True)
    metrics = {config:metric_summary(counts) for config,counts in scores.items()}
    return max(configs,key=lambda k:rank(metrics[k]))


def validate(args, model, cutoff, rule):
    region, adjacent, plan, quality, _, val = base.ortam_hazirla(args.proje)
    known = base.kayitlari_oku(args.proje,region,adjacent,plan,val,'dogrulama')
    seeds = {tuple(r['indices']):r for r in known}
    images,references = experiment.old.arrays(args.proje,'val')
    predict = spatial.exp33.predictor(model)
    totals, previews = {},{}
    for patient,_,ids,path in experiment.maps.patient_maps(
            args.proje,args.folds,args.onceki/'maps',splits=('val',)):
        image = images[ids]
        reference = references[ids].astype(bool)
        seed = experiment.old.seed_mask(seeds[tuple(ids)],quality)
        with np.load(path) as data:
            probability = data['prob'].astype('f')/255
        box, score = spatial.extract(image,probability,seed,predict)
        pred = np.zeros_like(seed)
        pred[box] = mask_for(seed[box],score,cutoff,rule)
        totals.setdefault(patient,np.zeros(3,dtype=int))[:] += experiment.counts(pred,reference)
        idx = int(np.argmax(reference.sum(axis=(1,2))))
        if patient not in previews or reference[idx].sum()>previews[patient][1].sum():
            previews[patient] = image[idx],reference[idx],pred[idx]
        print('Doğrulama',patient,flush=True)
    names = sorted(totals)
    assert set(names)=={item['hasta'] for item in val}
    values = experiment.metrics([totals[name] for name in names])
    with (args.cikti/'hasta_sonuclari.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['hasta','dice','duyarlilik','kesinlik','tp','fp','fn'])
        writer.writerows([name,*metrics,*totals[name]] for name,metrics in zip(names,values))
    print('Dice, duyarlılık ve kesinlik',values.mean(axis=0),flush=True)
    fig, axes = plt.subplots(4,4,figsize=(11,11),layout='constrained')
    for ax, name, metrics in zip(axes.flat,names,values):
        image, gt, pred = previews[name]
        color = np.zeros((*gt.shape,4))
        color[gt&pred] = [.1,.85,.3,.55]
        color[~gt&pred] = [1,.22,.12,.75]
        color[gt&~pred] = [.1,.55,1,.85]
        ax.imshow(image,cmap='gray',vmin=0,vmax=1)
        ax.imshow(color)
        ax.set_title(f'{name[5:]} | Hasta Dice {metrics[0]:.3f}')
        ax.axis('off')
    fig.suptitle('16 geliştirme hastası | Gerçek maskenin en geniş olduğu kesit\n'
                 'Yeşil: örtüşme   Kırmızı: fazla işaret   Mavi: kaçırılan bölge')
    fig.savefig(args.cikti/'mr_karsilastirma.png',dpi=125)
    plt.close(fig)


def main(args):
    args.cikti.mkdir(exist_ok=True,parents=True)
    checkpoint = args.cikti/'model.joblib'
    if checkpoint.exists():
        saved = joblib.load(checkpoint)
        validate(args,saved['model'],saved['cutoff'],saved['rule'])
        return
    records,rows = experiment.prepare(args.proje,args.onceki/'maps',args.folds)
    folds = json.loads((args.folds/'deney_plani.json').read_text(encoding='utf-8'))['folds']
    fingerprint = hashlib.sha256(Path(__file__).read_bytes())
    for _,_,_,path in records:
        fingerprint.update(path.name.encode())
    run_id = fingerprint.hexdigest()
    manifest = args.cikti/'egitim_kimligi.txt'
    if manifest.exists() and manifest.read_text() != run_id:
        raise ValueError('Ayar veya eğitim haritaları değişti. Yeni bir çıktı klasörü seçin.')
    manifest.write_text(run_id)
    candidates = pick_models(rows,folds)
    spec,cutoff,rule = exact_selection(args,candidates,records,rows,folds)
    print('Eğitimden seçilen ağırlık, eşik ve maske kuralı',spec,cutoff,rule,flush=True)
    model = fit(rows,spec)
    pending = checkpoint.with_suffix('.tmp')
    joblib.dump(dict(model=model,weights=spec,cutoff=cutoff,rule=rule),pending)
    pending.replace(checkpoint)
    validate(args,model,cutoff,rule)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--onceki',type=Path,default=Path('ciktilar/32_hasta'))
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/35_dengeli'))
    with threadpool_limits(2):
        main(parser.parse_args())
