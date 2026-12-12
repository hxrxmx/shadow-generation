"""Влияние подсказки о свете на белом фоне. Используются только сохранённые рендеры."""
import csv
import json

import lpips
import numpy as np
from PIL import Image
import torch

from compare import folders, tensor
from contact import object_light
from methods import extract_alpha, predictor
from opacity import apply
from shadows import crop, direction, read_scene
from studio import cache, root


@torch.inference_mode()
def evaluate(split, model, predict, metric, device, writer):
    paths = sorted(p.parent for p in folders[split].glob('*/scene.json'))
    if not paths:
        raise ValueError(f'Нет данных для {split}')
    for path in paths:
        image, mask = read_scene(path)
        original = np.array(Image.open(path/'target.png').convert('RGB'))
        alpha = extract_alpha(image, original)
        white = image.copy()
        white[~mask] = 255
        ref = apply(white, mask, alpha)
        info = json.loads((path/'scene.json').read_text())
        light = 'right' if info['light_side'] > 0 else 'left'
        default = 'right' if direction(white,mask)<0 else 'left'
        guess = object_light(white,mask)
        roi = crop(mask)
        results = {}
        # При одинаковом шуме достаточно двух генераций на три варианта выбора света.
        for side in ['left','right']:
            out = predict(white,mask,12000+int(path.name),light=side)
            assert np.array_equal(out[mask],image[mask]) and not (out>white).any()
            score = metric(tensor(out[roi],device),tensor(ref[roi],device)).item()
            a,b = extract_alpha(white,out)>.05, extract_alpha(white,ref)>.05
            iou = (a & b).sum()/max(1,(a | b).sum())
            results[side] = score,iou
            if model == 'flat-ddim' and split == 'desk-test':
                dest = cache/'white'/path.name
                dest.mkdir(parents=True,exist_ok=True)
                Image.fromarray(out).save(dest/(side+'.png'))
                if side == light:
                    Image.fromarray(ref).save(dest/'target.png')
                    Image.fromarray(white).save(dest/'input.png')
                    Image.fromarray(mask.astype('uint8')*255).save(dest/'mask.png')
        for rule,side in [('auto',default),('product',guess),('known',light)]:
            writer.writerow([split,path.name,model,light,rule,side,*results[side]])
    print(split,model,len(paths))


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    metric = lpips.LPIPS(net='alex').to(device).eval()
    with (root/'metrics/white.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['set','scene','model','light','rule','predicted','lpips','iou'])
        for name in ['flat-ddim','edge']:
            predict = predictor(name,None,device)
            for split in ['desk-test','scans-test']:
                evaluate(split,name,predict,metric,device,writer)
