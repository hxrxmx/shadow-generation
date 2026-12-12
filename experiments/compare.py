import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from studio import cache, root
from methods import extract_alpha, predictor
from shadows import crop, read_scene


folders = {
    'val': root.parent/'scenes/val',
    'test': root.parent/'scenes/test',
    'real': root.parent/'scenes/real',
    'scans-val': cache/'scans/val',
    'scans-test': cache/'scans/test',
    'desk-val': cache/'desk/val',
    'desk-test': cache/'desk/test',
    'photos': cache/'photos',
    'rooms': cache/'rooms',
}


def tensor(im, device):
    return torch.from_numpy(im).permute(2,0,1)[None].to(device)/127.5 - 1


def quality(image, mask, result, folder, metric, device):
    reference = np.array(Image.open(folder/'target.png').convert('RGB'))
    roi = crop(mask)
    score = metric(tensor(result[roi],device),tensor(reference[roi],device)).item()
    pred = extract_alpha(image,result) > .05
    target = extract_alpha(image,reference) > .05
    iou = np.count_nonzero(pred & target)/max(1,np.count_nonzero(pred | target))
    return score, iou


@torch.inference_mode()
def evaluate(split, method, predict, metric, device, destination):
    paths = sorted(p.parent for p in folders[split].glob('*/scene.json'))
    if not paths:
        raise ValueError(f'Нет данных для {split}')
    saved = cache/'predictions'/split/method
    saved.mkdir(parents=True,exist_ok=True)
    table = destination/split
    table.mkdir(parents=True,exist_ok=True)
    predict(*read_scene(paths[0]),seed=2026)
    values = []
    with (table/f'{method}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['scene','object','group','surface','lpips','iou','seconds'])
        for p in paths:
            im, mask = read_scene(p)
            info = json.loads((p/'scene.json').read_text())
            scene = int(p.name)
            # На всех фонах одного фото стартовый шум совпадает.
            seed = 12000 + (scene - scene%10 if split in ('photos','rooms') else scene)
            if device == 'cuda':
                torch.cuda.synchronize()
            tic = perf_counter()
            result = predict(im, mask, seed)
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = perf_counter()-tic
            if not np.array_equal(im[mask],result[mask]) or (result > im).any():
                raise RuntimeError(f'Изменился товар или осветлился фон в {p}')
            Image.fromarray(result).save(saved/f'{p.name}.png')
            scores = (None,None)
            if split not in ('photos','real','rooms'):
                scores = quality(im,mask,result,p,metric,device)
            writer.writerow([p.name,info.get('shape',info.get('object',info.get('id'))),
                             info.get('kind',info.get('group','photo')),info.get('surface','studio'),
                             *scores,seconds])
            values.append([*scores,seconds])
    means = np.mean(np.asarray(values,dtype=float),axis=0)
    print(split, method, len(paths), np.round(means,5), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    parser.add_argument('--sets',nargs='+',choices=folders,required=True)
    parser.add_argument('--methods',nargs='+',required=True)
    parser.add_argument('--out',type=Path,default=root/'metrics')
    args=parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    metric = None
    if any(s not in ('photos','real','rooms') for s in args.sets):
        import lpips
        metric = lpips.LPIPS(net='alex').to(device).eval()
    for name in args.methods:
        predict = predictor(name,args.model,device)
        for split in args.sets:
            evaluate(split,name,predict,metric,device,args.out)
        del predict


if __name__ == '__main__':
    main()
