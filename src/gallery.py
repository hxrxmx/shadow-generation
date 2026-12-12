import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def grid(split, ids, adapter, size=280, root=Path('.')):
    scenes = root / 'scenes' / split
    results = root / 'results' / split
    labels = ['Вход', 'Эллипс', 'SD 1.5']
    names = ['ellipse', 'sd']
    if adapter:
        labels.append('SD 1.5 + LoRA')
        names.append(adapter)
    if split != 'real':
        labels.append('Эталон')
    step = size + 4
    canvas = Image.new('RGB', (step*len(labels), len(ids)*step+44), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 18)
    except OSError:
        font = ImageFont.truetype('Arial.ttf', 18)
    for col, label in enumerate(labels):
        draw.text((step*col+step//2, 22), label, fill='#25272b', font=font, anchor='mm')
    for row, idx in enumerate(ids):
        scene = f'{idx:04d}'
        files = [scenes / scene / 'input.png']
        files.extend(results / name / f'{scene}.png' for name in names)
        if split != 'real':
            files.append(scenes / scene / 'target.png')
        for col, path in enumerate(files):
            with Image.open(path) as img:
                tile = img.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
            canvas.paste(tile, (col*step+2, row*step+46))
    return canvas


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='val')
    parser.add_argument('--ids', type=int, nargs='+', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    grid(args.split, args.ids, args.adapter).save(args.out, quality=94)
