import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from methods import proxy, extract_alpha
from shadows import read_scene
from opacity import apply
from studio import cache, root


def prepare(folder, dest):
    if (dest/'scene.json').exists():
        return
    info = json.loads((folder/'scene.json').read_text())
    image, mask = read_scene(folder)
    reference = np.array(Image.open(folder/'target.png').convert('RGB'))
    # Фон и упаковка меняются, карта тени из Blender остаётся той же.
    plain = proxy(mask, -info['light_side'])
    target = apply(plain, mask, extract_alpha(image, reference))
    dest.mkdir(parents=True,exist_ok=True)
    for name,pixels in [('input',plain),('target',target),('mask',mask.astype('uint8')*255)]:
        Image.fromarray(pixels).save(dest/f'{name}.png',compress_level=1)
    (dest/'scene.json').write_text(json.dumps(info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original',type=Path,default=root.parent/'scenes/train')
    parser.add_argument('--out',type=Path,default=cache/'normalized')
    args = parser.parse_args()
    for source, folder in [('studio',args.original), ('scan',cache/'scans/train')]:
        paths = sorted(folder.glob('*/scene.json'))
        for p in paths:
            prepare(p.parent, args.out/'train'/f'{source}_{p.parent.name}')
        print(source,len(paths), flush=True)
