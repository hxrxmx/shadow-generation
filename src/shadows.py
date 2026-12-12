from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def read_scene(path):
    path = Path(path)
    image = np.array(Image.open(path / 'input.png').convert('RGB'))
    mask = np.array(Image.open(path / 'mask.png').convert('L')) > 127
    return image, mask


def bounds(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError('Пустая маска товара')
    return (x.min() + x.max()) / 2, y.max(), np.ptp(x) + 1, np.ptp(y) + 1


def direction(image, mask):
    # На однотонном фоне светлая сторона кадра обычно ближе к источнику.
    strip = max(1, image.shape[1] // 10)
    left = image[:, :strip][~mask[:, :strip]]
    right = image[:, -strip:][~mask[:, -strip:]]
    if left.size and right.size and right.mean() > left.mean() + 2:
        return -1
    return 1


def ellipse(image, mask):
    cx, bottom, w, h = bounds(mask)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    cx += direction(image, mask) * .10 * w
    cy = bottom - .024 * h
    radius = ((x - cx) / (.60*w + .06*h))**2 + ((y - cy) / (.055*h))**2
    shade = gaussian_filter((radius < 1).astype('float32'), (.037*h, .06*h))
    shade[mask] = 0
    return np.rint(image * (1 - .34*shade[:, :, None])).astype('uint8')


def condition(image, mask):
    cx, bottom, w, h = bounds(mask)
    side = direction(image, mask)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    dx = (x - cx) * side - .24*h
    dy = y - bottom + .145*h
    zone = (dx / (.54*w + .37*h))**2 + (dy / (.335*h))**2 < 1
    zone &= ~mask
    word = 'right' if side == 1 else 'left'
    prompt = (f'studio product photo, soft gray cast shadow extending to the {word} '
              'on a plain light surface, realistic contact shadow, soft lighting')
    return zone, prompt


def composite(image, generated, mask, zone):
    # В переносе участвует только затемнение. Цвет стола берём с исходного фото.
    luma = image.astype('float32').mean(2)
    darkening = 1 - generated.astype('float32').mean(2) / np.maximum(luma, 1)
    darkening = gaussian_filter(darkening, 1.4)
    fade = gaussian_filter((zone | mask).astype('float32'), 5)
    shade = np.clip(darkening - .012, 0, .52) * np.clip(2*fade - 1, 0, 1)
    shade[~zone | mask] = 0
    return np.rint(image * (1 - shade[:, :, None])).astype('uint8')


def crop(mask):
    _, bottom, _, height = bounds(mask)
    top = max(0, bottom - round(.58*height))
    end = min(mask.shape[0], bottom + round(.20*height))
    return slice(top, end)
