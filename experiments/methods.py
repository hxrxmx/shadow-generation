import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import opacity
from studio import cache, root

sys.path.insert(0, str(root.parent/'src'))
from shadows import bounds, direction, ellipse, read_scene

methods = ['ellipse', 'projection', 'lora', 'matte', 'unet', 'ddim', 'ddim-mean',
           'edge', 'flat-ddim']


def projection(image, mask):
    """Сплющиваем силуэт относительно опоры и сдвигаем верх к тёмному краю."""
    _, bottom, _, h = bounds(mask)
    side = direction(image,mask)
    compression = .19
    shift = .36 * side
    # Для PIL нужна обратная матрица преобразования.
    matrix = (1, shift/compression, -shift*bottom/compression,
              0, 1/compression, bottom*(1-1/compression))
    layer = Image.fromarray(mask.astype('uint8')*255)
    matte = layer.transform(layer.size, Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR)
    shadow = gaussian_filter(np.float32(matte)/255, .041*h)
    contact = mask.copy()
    contact[:max(0,bottom-round(h*.14))] = False
    near = gaussian_filter(contact.astype('float32'), .018*h)
    return opacity.apply(image, mask, .32*shadow + .19*near)


def proxy(mask, side):
    cx, _, w, _ = bounds(mask)
    y,x = np.mgrid[-1:1:512j, -1:1:512j]
    floor = 1 - .026*(x*x+y*y) - side*.037*x - .035*y
    clean = np.rint(floor[...,None] * [230,232,231]).astype('uint8')
    u = (np.where(mask)[1] - cx)/(w/2)
    light = 1 - .11*side*u - .2*u**2
    clean[mask] = (light[:,None]*[130,154,182]).clip(0,255)
    return clean


def extract_alpha(image, result):
    before = image.astype('float32').sum(2)
    after = result.astype('float32').sum(2)
    return (before-after)/np.maximum(before,1)


def predictor(method, model_dir, device):
    if method == 'ellipse':
        return lambda im, mask, seed: ellipse(im,mask)
    if method == 'projection':
        return lambda im, mask, seed: projection(im,mask)
    if method in ('edge', 'flat-ddim'):
        import contact
        return contact.predictor(method, device, folder=root, steps=4, count=4,
                                 paired=True, temperature=.55)
    if method in ('unet-old','unet','ddim-old','ddim','ddim-mean'):
        weights = {'unet-old': cache/'old'/'shadow-1200.safetensors',
                   'unet': root/'shadow.safetensors',
                   'ddim-old': cache/'ddim-base'/'shadow-1800.safetensors',
                   'ddim': root/'diffusion.safetensors'}
        diffusion = method.startswith('ddim')
        multi = method == 'ddim-mean'
        net = opacity.restore(weights['ddim' if multi else method], device, diffusion)
        def run(im, mask, seed):
            layer = opacity.predict(net, mask, direction(im,mask), seed if diffusion else None,
                                    count=4 if multi else 1)
            return opacity.apply(im,mask,layer)
        return run
    from model import Inpainting, load_lora
    model = Inpainting(model_dir)
    path = root.parent/'checkpoints'/'lora-0750.safetensors'
    if method in ('matte','fast'):
        path = root/'matte.safetensors'
    load_lora(model.unet, path)
    if method == 'lora':
        return model.predict
    if method in ('silhouette','matte','fast'):
        def generate(im,mask,seed):
            plain = proxy(mask, direction(im,mask))
            steps = 10 if method == 'fast' else 18
            result = model.predict(plain,mask,seed,steps)
            return opacity.apply(im,mask,extract_alpha(plain,result))
        return generate
    raise ValueError(method)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--method', choices=methods, default='flat-ddim')
    parser.add_argument('--light', choices=['left','right','product'],
                        help='Для edge и flat-ddim можно указать сторону света или оценить её по товару')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path, default=cache/'result.png')
    args = parser.parse_args()
    if args.light and args.method not in ('flat-ddim','edge'):
        parser.error('Для выбора стороны света задай --method edge или flat-ddim')
    image, mask = read_scene(args.folder)
    if image.shape[:2] != (512,512) or mask.shape != (512,512) or not mask.any():
        parser.error('Нужны input.png и непустая mask.png размером 512 × 512')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.method in ('lora','matte') and device == 'cpu':
        parser.error('Для Stable Diffusion нужна CUDA')
    run = predictor(args.method, args.model, device)
    options = {'light':args.light} if args.light else {}
    result = run(image, mask, args.seed, **options)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(args.out)
    print(args.out)
