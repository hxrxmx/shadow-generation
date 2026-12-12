import json

import numpy as np
from PIL import Image, ImageFilter

from studio import cache, root, surfaces, backdrop, table


def make_photos():
    for path in sorted((root / 'cutouts').glob('*.png')):
        idx, name = path.stem.split('-', 1)
        idx = int(idx)
        obj = Image.open(path).convert('RGBA')
        obj.thumbnail((340, 311), Image.Resampling.LANCZOS)
        pos = ((512-obj.width)//2, 272-obj.height//2)
        mask = Image.new('L', (512,512))
        mask.paste(obj.getchannel('A'),pos)
        # У края вырезки на белом фоне остаётся узкая светлая полоса.
        mask = mask.filter(ImageFilter.MinFilter(3))
        mask = mask.point(lambda v: min(255, max(0, (v-45)*255/165)))
        mask = mask.filter(ImageFilter.GaussianBlur(.3))
        item = Image.new('RGB',(512,512))
        item.paste(obj.convert('RGB'),pos)

        side = 1 if idx % 2 else -1
        for n in range(5):
            room = None
            if n == 0:
                y, x = np.mgrid[-1:1:512j, -1:1:512j]
                light = 1 - .026*(x*x+y*y) + side*.037*x - .035*y
                bg = np.rint(light[..., None] * [236,233,226]).astype('uint8')
                surface = 'studio'
            elif n <= 2:
                index = (idx*5 + (7 if n==1 else 0)) % len(surfaces)
                surface = surfaces[index]
                bg = backdrop(index, side, idx+400*n, wall=n==1)
            else:
                bg, room, surface = table(idx, side, n)
            subset = 'photos' if n < 3 else 'rooms'
            scene = cache/subset/f'{idx*10+n:04d}'
            scene.mkdir(exist_ok=True, parents=True)
            out = Image.composite(item, Image.fromarray(bg), mask)
            out.save(scene/'input.png')
            mask.point(lambda v: 255 if v>80 else 0).save(scene/'mask.png')
            group = 'photo' if idx < 16 else 'tech'
            info = dict(id=name, group=group, surface=surface, light_side=side, view=n)
            if room:
                info['room'] = room
            (scene/'scene.json').write_text(json.dumps(info))


if __name__ == '__main__':
    make_photos()
