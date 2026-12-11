"""Evaluate the frozen experiment 34 on the original, held-out patient test split."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage
from threadpoolctl import threadpool_limits

spatial = importlib.import_module("34_uzamsal")
experiment = spatial.exp32
base = experiment.base


def make_predictor(project, pixel_model):
    context = base.modul_oku("baglam_test", project / "12_baglam_deneyi.py")
    texture = base.modul_oku("doku_test", project / "11_doku_ozellikleri.py")
    with np.load(pixel_model, allow_pickle=False) as artifact:
        m = dict(artifact)
    lin, quad, bias = context.hizli_skor_parametreleri(
        m["w"], float(m["b"]), m["phi_ortalama"], m["phi_olcek"], True, d=40)
    projection = (m["pca_bilesenler"] /
                  (m["ozellik_olcek"][:, None]*m["z_olcek"][None, :])).astype("f")
    offset = (((-m["ozellik_ortalama"]/m["ozellik_olcek"]-m["pca_ortalama"])
               @m["pca_bilesenler"]-m["z_ortalama"])/m["z_olcek"]).astype("f")
    lin32, quad32 = lin.astype("f"), quad.astype("f")
    coordinates = [np.divmod(np.arange(start, start+8192), 256)
                   for start in range(0, 65536, 8192)]

    def predict(images):
        probabilities = np.empty(images.shape, dtype="d")
        rounded = np.empty(images.shape, dtype="f")
        maps = np.empty((*images.shape,9), dtype="f")
        for j, image in enumerate(images):
            prepared = context.goruntu_hazirla(image)
            maps[j] = prepared[1][..., [0,1,6,7,8,19,25,26,9]]
            for block, (rr,cc) in enumerate(coordinates):
                f = context.ozellik_al(prepared,rr,cc,texture)
                a32 = f.astype("f")@projection+offset
                raw32 = context.hizli_skor(a32,lin32,quad32,bias,True)
                start = block*8192
                rounded[j].ravel()[start:start+8192] = np.exp(-np.logaddexp(0.,-raw32))
                for shift in (0,4096):
                    values = f[shift:shift+4096]
                    z = ((values-m["ozellik_ortalama"])/m["ozellik_olcek"]-
                         m["pca_ortalama"])@m["pca_bilesenler"]
                    a = (z-m["z_ortalama"])/m["z_olcek"]
                    score = context.hizli_skor(a,lin,quad,bias,True)
                    part = slice(start+shift,start+shift+4096)
                    probabilities[j].ravel()[part] = np.exp(-np.logaddexp(0.,-score))
        probabilities = ndimage.gaussian_filter(probabilities,(0,1,1),mode="mirror")
        rounded = ndimage.gaussian_filter(rounded,(0,1,1),mode="mirror")
        return probabilities, np.rint(rounded*255).astype("B"), maps
    return predict


def predict_scan(images, pixel_predictor, region, quality, plan, rule, boundary):
    probabilities, quantized, maps = pixel_predictor(images)
    labels, ids, sizes, _, features = region.describe_regions(
        probabilities,maps,float(plan["pixel_threshold"]))
    selected = base.bolge_sec(
        dict(features=features, ids=ids, sizes=sizes[ids]),quality,"tek_bolge")
    seed = np.isin(labels,selected)
    box, score = spatial.extract(images,quantized.astype("f")/255,seed,boundary)
    mask = np.zeros_like(seed)
    mask[box] = spatial.filters(seed[box],score,rule["threshold"],rule["method"])
    return mask, seed, quantized


def main(args):
    args.cikti.mkdir(parents=True,exist_ok=True)
    pred_dir = args.cikti / "tahminler"
    pred_dir.mkdir(exist_ok=True)
    project = args.proje
    data = project / "veri_hazir"
    region, adjacent, plan, quality, train, val = base.ortam_hazirla(project)
    test = base.csv_oku(data / "ids_test.csv")
    groups = [{r["hasta"] for r in rows} for rows in (train,val,test)]
    if any(groups[a]&groups[b] for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError("Eğitim, doğrulama ve test hastaları çakışıyor.")
    pixel_path = project / "ciktilar/16_pca_bilgi_kontrolu/secili_model.npz"
    refine_path = args.onceki / "sinir_modeli.joblib"
    rule_path = args.deney34 / "egitim_secimi.json"
    selector_path = project / "ciktilar/17_bolge_secimi/bolge_kalitesi.npz"
    selector_rule = selector_path.with_name("egitimden_secim.json")
    rule = json.loads(rule_path.read_text(encoding="utf-8"))
    model = joblib.load(refine_path)
    if model["kernel"]:
        raise ValueError("34. deney doğrusal sınır modelini kullanır.")
    boundary = spatial.exp33.predictor(model["model"])
    pixel_predictor = make_predictor(project,pixel_path)

    # Check the reconstruction on development data before using the test images.
    probe = "TCGA_DU_6404"
    val_records = base.kayitlari_oku(project,region,adjacent,plan,val,"dogrulama")
    val_record, = [r for r in val_records if r["patient"]==probe]
    ix = val_record["indices"]
    val_images,val_masks = experiment.old.arrays(project,"val")
    reproduced, seed, quantized = predict_scan(
        val_images[ix],pixel_predictor,region,quality,plan,rule,boundary)
    if not np.array_equal(seed,experiment.old.seed_mask(val_record,quality)):
        raise ValueError("Doğrulama için başlangıç maskesi eşleşmedi.")
    matches = list((args.onceki/"maps").glob(f"val_{probe}_*.npz"))
    if len(matches)==1:
        with np.load(matches[0]) as cached:
            if not np.array_equal(quantized,cached["prob"]):
                raise ValueError("Doğrulama için piksel haritası eşleşmedi.")
    baseline, = [r for r in base.csv_oku(args.deney34/"hasta_sonuclari.csv") if r["hasta"]==probe]
    if experiment.counts(reproduced,val_masks[ix].astype(bool)) != [int(baseline[k]) for k in ("tp","fp","fn")]:
        raise ValueError("34. deneyin doğrulama ölçümü yeniden üretilemedi.")
    print("34. deneyin doğrulama tahmini yeniden üretildi.",flush=True)

    paths = [pixel_path,refine_path,selector_path,selector_rule,rule_path,data/"X_test.npy",data/"ids_test.csv"]
    hashes = {path.name:base.sha256(path) for path in paths}
    hashes["kod"] = base.sha256(Path(__file__))
    base.json_yaz(args.cikti/"sabit_ayarlar.json",dict(
        deney=34, piksel_esigi=plan["pixel_threshold"], secim=rule, sha256=hashes))
    fingerprint = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    images = np.load(data/"X_test.npy",mmap_mode="r",allow_pickle=False)
    if len(images)!=len(test):
        raise ValueError("Test görüntü ve kimlik sayısı farklı.")
    runs = []
    for patient, index in adjacent.consecutive_runs(test):
        ix = np.asarray(index)
        destination = pred_dir / f"{patient}_{ix[0]}_{fingerprint}.npz"
        if not destination.exists():
            mask, _, _ = predict_scan(images[ix],pixel_predictor,region,quality,plan,rule,boundary)
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary,mask=mask,indices=ix)
            temporary.replace(destination)
        runs.append((patient,ix,destination))
        print(f"Test tahmini hazır · {patient}",flush=True)

    # Reference masks are opened only after every prediction has been saved.
    references = np.load(data/"y_test.npy",mmap_mode="r",allow_pickle=False)
    if references.shape != images.shape:
        raise ValueError("Test maskelerinin ölçüleri farklı.")
    totals = {}
    for patient,ix,path in runs:
        with np.load(path,allow_pickle=False) as saved:
            if not np.array_equal(ix,saved["indices"]):
                raise ValueError(f"Test tahmin sırası farklı: {patient}")
            count = experiment.counts(saved["mask"],references[ix].astype(bool))
        totals.setdefault(patient,np.zeros(3,dtype=int))[:] += count
    if set(totals)!=groups[2]:
        raise ValueError("Testte hasta eksik.")
    metrics = experiment.metrics(list(totals.values()))
    with (args.cikti/"hasta_sonuclari.csv").open("w",encoding="utf-8-sig",newline="") as source:
        writer=csv.writer(source)
        writer.writerow(["hasta","dice","duyarlilik","kesinlik","tp","fp","fn"])
        writer.writerows([patient,*row,*totals[patient]] for patient,row in zip(totals,metrics))
    result = dict(zip(("dice","duyarlilik","kesinlik"),metrics.mean(axis=0).tolist()))
    result.update(hasta=len(totals),kesit=len(test),dice_80_ustu=int(np.sum(metrics[:,0]>.8)),
                  ortusme_yok=int(sum(count[0]==0 for count in totals.values())))
    base.json_yaz(args.cikti/"test_ozeti.json",result)
    print(result,flush=True)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proje",type=Path,default=Path.cwd())
    parser.add_argument("--onceki",type=Path,default=root/"ciktilar/32_hasta")
    parser.add_argument("--deney34",type=Path,default=root/"ciktilar/34_uzamsal")
    parser.add_argument("--cikti",type=Path,default=root/"ciktilar/34_test")
    with threadpool_limits(1):
        main(parser.parse_args())
