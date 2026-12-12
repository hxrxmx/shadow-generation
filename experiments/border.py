"""Ошибка затемнения в полосе шириной четыре пикселя вокруг товара."""
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

from compare import folders
from methods import extract_alpha
from shadows import read_scene
from studio import cache, root


def errors(path, predictions):
    image, mask = read_scene(path)
    band = maximum_filter(mask, size=9) & ~mask
    ref = extract_alpha(image, np.array(Image.open(path/'target.png').convert('RGB')))
    dark = band & (ref > .05)
    rows = []
    for model in ['ellipse','unet','ddim-mean','edge','flat-ddim']:
        png = predictions/model/(path.name+'.png')
        pred = extract_alpha(image, np.array(Image.open(png).convert('RGB')))
        diff = np.abs(pred-ref)
        value = diff[dark].mean() if dark.any() else None
        rows.append([path.name, model, diff[band].mean(), value])
    return rows


if __name__ == '__main__':
    dest = root/'metrics'/'border'
    dest.mkdir(exist_ok=True,parents=True)
    for split in ['desk-test','scans-test','test']:
        images = sorted(p.parent for p in folders[split].glob('*/scene.json'))
        if not images:
            raise ValueError(f'Нет данных для {split}')
        predictions = cache/'predictions'/split
        with (dest/(split+'.csv')).open('w',newline='') as f, ThreadPoolExecutor(4) as pool:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['scene','method','edge_mae','shadow_edge_mae'])
            for rows in pool.map(lambda path: errors(path,predictions), images):
                writer.writerows(rows)
        print(split,len(images))
