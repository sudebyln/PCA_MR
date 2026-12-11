"""PCA ve lojistik regresyonla kesit sürekliliği ve güven bölgesi deneyi."""
import argparse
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

balance = importlib.import_module('35_dengeli')
spatial = balance.spatial
exp32 = balance.experiment
original_features = exp32.features


def features(image, probability, seed):
    position, base = original_features(image, probability, seed)
    if base is None:
        return position, base
    z,y,x = position
    fields = [base]
    trust = np.clip((probability-.45)/.45,0,1)
    core = ndi.maximum_filter(seed,size=(1,11,11)) & (trust>.25)
    depth = ndi.distance_transform_edt(~core,sampling=(3,1,1))
    fields.append(np.minimum(depth[position],35))
    for sigma in ((1.,2.,2.),(2.,5.,5.)):
        evidence = ndi.gaussian_filter(trust,sigma)
        context = ndi.gaussian_filter(core.astype('f'),sigma)
        fields.extend([evidence[position],context[position]])
    # Ön ve sonraki kesitteki yerel güveni ayrı ayrı ölç.
    area = seed.sum(axis=(1,2))
    normalizer = max(1,area.max())
    local = ndi.gaussian_filter(probability,(0,3,3))
    for delta in (-2,-1,1,2):
        neighbor = z+delta
        closest = np.clip(neighbor,0,len(image)-1)
        present = neighbor==closest
        fields.extend([local[closest,y,x]*present,area[closest]/normalizer*present])
    raw = image[position]
    quantiles = np.percentile(image[seed],[10,25,50,75,90])
    spread = max(.04,quantiles[3]-quantiles[1])
    probability_here = probability[position]
    fields.extend([np.maximum(0,quantiles[0]-raw)/spread,
                   np.maximum(0,raw-quantiles[4])/spread,
                   (raw-quantiles[2])*probability_here/spread])
    return position,np.column_stack(fields).astype('f')


def get_rows(args, records):
    destination = args.cikti/'samples'
    destination.mkdir(exist_ok=True)
    images, references = exp32.old.arrays(args.proje,'train')
    rows = []
    for patient,_,indices,path in records:
        packet = destination/f'{path.stem}.npz'
        if not packet.exists():
            with np.load(path) as data:
                p = data['prob'].astype('f')/255
            seed = exp32.main_seed(p)
            ref = references[indices].astype(bool)
            pos, f = features(images[indices],p,seed)
            if f is None:
                rows.append((patient,None,None,0,ref.sum()))
                continue
            rng = np.random.default_rng(98823+int(indices[0]))
            take = rng.choice(len(f),min(5500,len(f)),replace=False)
            temporary = packet.with_name(f'{packet.stem}.tmp.npz')
            np.savez_compressed(temporary,x=f[take],y=ref[pos][take],size=len(f),ref=ref.sum())
            temporary.replace(packet)
            print('Eğitim özellikleri',patient,flush=True)
        with np.load(packet) as saved:
            rows.append((patient,saved['x'],saved['y'],int(saved['size']),int(saved['ref'])))
    return rows


def main(args):
    args.cikti.mkdir(exist_ok=True,parents=True)
    exp32.features = features
    checkpoint = args.cikti/'model.joblib'
    if checkpoint.exists():
        saved = joblib.load(checkpoint)
    else:
        records = list(exp32.maps.patient_maps(args.proje,args.folds,args.onceki/'maps',splits=('train',)))
        rows = get_rows(args,records)
        folds = json.loads((args.folds/'deney_plani.json').read_text(encoding='utf-8'))['folds']
        candidates = balance.pick_models(rows,folds)
        spec,cutoff,rule = balance.exact_selection(args,candidates,records,rows,folds)
        print('Eğitimde seçilen ayarlar',spec,cutoff,rule,flush=True)
        saved = dict(model=balance.fit(rows,spec),weights=spec,cutoff=cutoff,rule=rule)
        pending = checkpoint.with_suffix('.tmp')
        joblib.dump(saved,pending)
        pending.replace(checkpoint)
    balance.validate(args,saved['model'],saved['cutoff'],saved['rule'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--onceki',type=Path,default=Path('ciktilar/32_hasta'))
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/36_sureklilik'))
    with threadpool_limits(2):
        main(parser.parse_args())
