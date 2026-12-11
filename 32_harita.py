"""PCA + lojistik regresyon: 78 hastada grup disi olasilik haritalari."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

base = importlib.import_module('20_bolge_deneyi')
boundary = importlib.import_module('27_boyut')


def patient_maps(project, root, output, existing_only=False, splits=("train","val")):
    region, adjacent, _, quality, train, val = base.ortam_hazirla(project)
    context = base.modul_oku('ctx12',project/'12_baglam_deneyi.py')
    texture = base.modul_oku('texture11',project/'11_doku_ozellikleri.py')
    folds = json.loads((root/'deney_plani.json').read_text())['folds']
    held = [p for fold in folds for p in fold]
    assert len(set(held)) == len(held) and set(held)=={r['hasta'] for r in train}
    for split, records in [('train',train),('val',val)]:
        if split not in splits:
            continue
        images = np.load(project/'veri_hazir'/f'X_{split}.npy',mmap_mode='r')
        digest = base.sha256(project/'veri_hazir'/f'X_{split}.npy')
        for patient, indices in adjacent.consecutive_runs(records):
            ids = np.asarray(indices)
            if split=='train':
                fold = next(j for j,group in enumerate(folds) if patient in group)
                path = root/f'fold{fold}'/'uniform.npz'
            else:
                path = project/'ciktilar/16_pca_bilgi_kontrolu/secili_model.npz'
            tag = hashlib.sha256((digest+base.sha256(path)+str(ids.tolist())).encode()).hexdigest()[:12]
            dest = output/f'{split}_{patient}_{tag}.npz'
            if dest.exists():
                yield patient,split,ids,dest
                continue
            if existing_only:
                continue
            with np.load(path) as f:
                m=dict(f)
            lin,q,b = context.hizli_skor_parametreleri(m['w'],float(m['b']),m['phi_ortalama'],m['phi_olcek'],True,d=40)
            projection=(m['pca_bilesenler']/(m['ozellik_olcek'][:,None]*m['z_olcek'])).astype('f')
            offset=(((-m['ozellik_ortalama']/m['ozellik_olcek']-m['pca_ortalama'])@m['pca_bilesenler']-m['z_ortalama'])/m['z_olcek']).astype('f')
            prob=np.empty((len(ids),256,256),'f')
            for j,i in enumerate(ids):
                ready=context.goruntu_hazirla(images[i])
                for start in range(0,65536,8192):
                    rows,cols=np.divmod(np.arange(start,start+8192),256)
                    f=context.ozellik_al(ready,rows,cols,texture).astype('f')
                    a=f@projection+offset
                    score=context.hizli_skor(a,lin.astype('f'),q.astype('f'),b,True)
                    prob[j].ravel()[start:start+8192]=np.exp(-np.logaddexp(0.,-score))
            prob=ndi.gaussian_filter(prob,(0,1,1),mode='mirror')
            np.savez_compressed(dest,prob=np.rint(prob*255).astype('B'),indices=ids)
            print(split,patient,flush=True)
            yield patient,split,ids,dest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proje',type=Path,default=Path('.'))
    parser.add_argument('--folds',type=Path,default=Path(__file__).parent/'training_v1')
    parser.add_argument('--cikti',type=Path,default=Path('ciktilar/32_hasta'))
    args=parser.parse_args()
    cache=args.cikti/'maps'
    cache.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1):
        list(patient_maps(args.proje,args.folds,cache))
