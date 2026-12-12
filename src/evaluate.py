import argparse
import csv
from pathlib import Path
from time import perf_counter

import lpips
import numpy as np
import torch
from PIL import Image

from model import Inpainting, load_lora
from shadows import crop, ellipse, read_scene


def tensor(image):
    return torch.from_numpy(image).permute(2, 0, 1)[None].cuda() / 127.5 - 1


@torch.inference_mode()
def measure(folder, method, model, metric, output):
    image, mask = read_scene(folder)
    seed = 12000 + int(folder.name)
    if method == 'ellipse':
        start = perf_counter()
        pred = ellipse(image, mask)
    else:
        torch.cuda.synchronize()
        start = perf_counter()
        pred = model.predict(image, mask, seed)
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    if not np.array_equal(image[mask], pred[mask]):
        raise ValueError(f'Товар изменился в {folder}')
    Image.fromarray(pred).save(output / f'{folder.name}.png')
    score = None
    if metric is not None:
        roi = crop(mask)
        gt = np.array(Image.open(folder / 'target.png').convert('RGB'))
        score = metric(tensor(pred[roi]), tensor(gt[roi])).item()
    return folder.name, method, score, seconds


def evaluate(args):
    paths = sorted(p.parent for p in (args.data / args.split).glob('*/input.png'))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f'Нет данных для {args.split}')
    methods = {}
    if not args.only_lora:
        methods.update({'ellipse': None, 'sd': None})
    for path in args.adapters:
        methods[path.stem] = path
    if not methods:
        raise ValueError('Укажи путь до весов LoRA')

    metric = None if args.split == 'real' else lpips.LPIPS(net='alex').cuda().eval()
    model = Inpainting(args.model, guidance=args.guidance, strength=args.strength)
    for name, path in methods.items():
        dest = args.out / args.split / name
        dest.mkdir(exist_ok=True, parents=True)
        if path is not None:
            load_lora(model.unet, path)
        image, mask = read_scene(paths[0])
        if name == 'ellipse':
            ellipse(image, mask)
        else:
            model.predict(image, mask, seed=100)
        rows = []
        with (dest / 'metrics.csv').open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['scene', 'method', 'lpips', 'seconds'])
            for i, folder in enumerate(paths, 1):
                row = measure(folder, name, model, metric, dest)
                writer.writerow(row)
                f.flush()
                rows.append(row)
                if i % 10 == 0:
                    print(name, i, '/', len(paths), flush=True)
        score = np.mean([r[2] for r in rows]) if metric is not None else None
        print(name, 'LPIPS', score, 'сек/фото', np.mean([r[3] for r in rows]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('scenes'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--guidance', type=float, default=1.0)
    parser.add_argument('--strength', type=float, default=.85)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--split', choices=['val', 'test', 'real'], default='val')
    parser.add_argument('--adapters', type=Path, nargs='+', default=[])
    parser.add_argument('--only-lora', action='store_true')
    parser.add_argument('--limit', type=int)
    evaluate(parser.parse_args())
