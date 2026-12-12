from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates

root = Path(__file__).resolve().parent
cache = root / 'cache'
surfaces = [
    'wood_table_001', 'natural_walnut_veneer', 'white_oak_veneer', 'black_oak_veneer',
    'marble_01', 'concrete_floor_02', 'smooth_concrete_floor', 'slate_floor',
    'terrazzo_tiles', 'rough_linen', 'granite_tile_02', 'blue_plaster_wall',
    'beige_wall_001', 'painted_plaster_wall', 'brown_leather', 'bamboo_veneer',
]

# Пары «направление камеры, сторона окна» для двух видов каждой комнаты.
rooms = {
    'kiara_interior': [(111, 1), (174, -1)],
    'brown_photostudio_04': [(175, 1), (306, -1)],
    'warm_restaurant': [(128, 1), (242, -1)],
    'glasshouse_interior': [(133, 1), (286, -1)],
    'studio_country_hall': [(72, 1), (120, -1)],
    'poly_haven_studio': [(94, 1), (154, -1)],
}


@lru_cache(maxsize=16)
def texture(name):
    with Image.open(cache / 'textures' / f'{name}.jpg') as img:
        img = img.convert('RGB')
        if 'veneer' in name or name == 'wood_table_001':
            img = img.transpose(Image.Transpose.ROTATE_90)
        return img


def backdrop(index, side, seed, wall=True):
    rng = np.random.default_rng(seed)
    name = surfaces[index]
    pic = texture(name)
    x0, y0 = rng.integers(0, 170, 2)
    floor = pic.crop((x0, y0, x0 + 850, y0 + 840))
    # К дальнему краю стола текстура уходит в перспективу.
    base = floor.transform((512, 512), Image.Transform.QUAD,
                           (0, 0, 140, 840, 710, 840, 850, 0), Image.Resampling.BICUBIC)
    bg = np.asarray(base.filter(ImageFilter.GaussianBlur(.6)), dtype=np.float32)
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    bg = bg * .90 + 15
    bg *= (1 - .04*y + .11*side*x - .025*x*x)[..., None]

    if wall:
        wall_color = rng.choice(['ded8cc', 'b7cbd4', 'bfc9bf', 'e0d0bf', 'b4acaa', '717c83'])
        plaster = texture('painted_plaster_wall').resize((512, 512)).convert('L')
        tint = np.array(list(bytes.fromhex(wall_color)))
        light = 1 + .14*side*x - .07*(y+1) + (np.array(plaster, dtype=float)-140)/1150
        wall_img = light[..., None] * tint
        line = rng.uniform(-.54, -.18)
        mix = ((y-line)/.019).clip(-20, 20)
        mix = 1/(1+np.exp(-mix))
        bg = mix[..., None]*bg + (1-mix[..., None])*wall_img
        bg *= 1 - .11*np.exp(-((y-line)/.09)**2)[..., None]
    return np.rint(bg.clip(0, 255)).astype('uint8')


@lru_cache(maxsize=12)
def interior(name, side):
    with Image.open(cache/'panoramas'/(name+'.jpg')) as im:
        im.draft('RGB', (2048,1024))
        pano = np.asarray(im.convert('RGB'))
    yaw = next(angle for angle, window in rooms[name] if window == side)
    y,x = np.mgrid[0:256, 0:512]
    u, v = (x-256)/560, (y-100)/560
    px = (yaw/360 + np.arctan(u)/(2*np.pi)) * pano.shape[1]
    py = (.5 + np.arctan2(v, np.sqrt(1+u*u))/np.pi) * pano.shape[0]
    rgb = [map_coordinates(c, [py,px], order=1) for c in pano.transpose(2,0,1)]
    return Image.fromarray(np.stack(rgb, axis=2)).filter(ImageFilter.GaussianBlur(5))


def table(idx, side, view):
    name = list(rooms)[(idx+3*view) % len(rooms)]
    material = [2, 1, 4, 15, 6, 0, 9, 2][(idx//2+3*view) % 8]
    floor = backdrop(material, side, idx+400*view, wall=False)
    background = floor.astype('float32')
    y = np.arange(256)[:,None,None]
    border = 215 + 12*((idx+view) % 3)
    blend = 1/(1+np.exp((y-border)/1.9))
    background[:256] += blend*(np.asarray(interior(name,side))-background[:256])
    return np.rint(background).astype('uint8'), name, surfaces[material]
