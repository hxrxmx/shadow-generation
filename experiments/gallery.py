import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
from PIL import Image

from studio import cache, root
from compare import folders
from methods import methods

photos = [
    'Чипсы','Банка кофе','Томатный суп','Тунец','Консервы','Банан','Яблоко','Кувшин',
    'Спрей','Миска','Кружка','Дрель','Футбольный мяч','Теннисный мяч','Таймер','Кубик',
]
packages = ['Крекеры', 'Сахар', 'Горчица', 'Пудинг', 'Желе', 'Белый флакон']
devices = [
    'Геймпад Xbox', 'Apple eMac', 'Mac mini', 'Наушники Sony',
    'CD-плеер Panasonic', 'Sony Walkman', 'iPod Classic', 'Nintendo Switch',
]
scans = [
    'Объектив Nikon','Колонка JBL','Наушники Razer','Будильник',
    'Кружка','Форма для выпечки','Цветочный горшок','Кашпо',
    'Крем','Инозитол','Протеин','Кофе',
    'Кроссовок Reebok','Ботинок Timberland','Кроссовок PureCadence','Кроссовок Ghost',
    'Коробка кофе','Картридж','Упаковка газировки','Кексы',
    'Рюкзак JanSport','Ланчбокс','Рюкзак Olive Kids','Сумка',
]


def encode(im, **options):
    buf = BytesIO()
    im.save(buf, format='WEBP', **options)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def layer(before, path):
    # Результаты отличаются только затемнением. Храним один фон на все методы.
    after = np.array(Image.open(path).convert('RGB'), dtype='float32').sum(2)
    amount = (before-after)/np.maximum(1,before)
    factor = 255 - np.rint(amount.clip(0,1)*255).astype('uint8')
    return encode(Image.fromarray(factor),lossless=True,method=1)


def label(split, number, info):
    if split in ('photos','rooms'):
        variant = ['Студия','У стены','Фактура','Интерьер 1','Интерьер 2'][info['view']]
        if info['group'] == 'tech':
            return devices[number//10 - len(photos)], variant, 'Техника'
        return photos[number//10], variant, 'Фото'
    if split == 'real':
        return packages[number//2], f'Ракурс {number%2+1}', 'Фото'
    if split == 'desk-test':
        return info['name'], f"Ракурс {info['view']+1}", 'На столе'
    if split == 'scans-test':
        item = number//10
        idx = item//16 * 4 + item%16-12
        return scans[idx], f"Ракурс {info['view']+1}", '3D-сканы'
    product = 'Флакон' if info['kind'] == 'bottle' else 'Коробка'
    return f"{product} {info['shape']}", f'Сцена {number%10//2+1}', 'Студия'


def prepare(split, path, scores):
    info = json.loads((path/'scene.json').read_text())
    name, view, group = label(split, int(path.name), info)
    source = Image.open(path/'input.png').convert('RGB')
    y,x = np.where(np.asarray(Image.open(path/'mask.png').convert('L')) > 127)
    focus = [int((x.min()+x.max())//2), int(y.max())]
    before = np.asarray(source,dtype='float32').sum(2)
    base = cache/'predictions'/split
    layers = {key:layer(before,base/key/(path.name+'.png')) for key in methods}
    if (path/'target.png').exists():
        layers['target'] = layer(before,path/'target.png')
    return dict(name=name, view=view, group=group, id=split+'/'+path.name, focus=focus,
                image=encode(source,quality=94,method=3), layers=layers,
                scores=scores.get(path.name,{}), source=info.get('id',info.get('object','')))


def rows(split):
    scores = {}
    if split in ('test','scans-test','desk-test'):
        for method in methods:
            with (root/'metrics'/split/(method+'.csv')).open() as f:
                for row in csv.DictReader(f):
                    scores.setdefault(row['scene'],{})[method] = [
                        round(float(row['lpips']),4), round(float(row['iou']),3)]
    paths = sorted(p.parent for p in folders[split].glob('*/scene.json'))
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda p: prepare(split,p,scores), paths))


if __name__ == '__main__':
    data = []
    for split, expected in [('photos',72),('rooms',48),('real',12),('scans-test',96),
                            ('test',100),('desk-test',48)]:
        batch = rows(split)
        if len(batch) != expected:
            raise ValueError(f'{split} — ожидалось {expected}, есть {len(batch)}')
        data.extend(batch)
        print(split,len(batch),flush=True)
    layout = (root/'viewer.html.in').read_text()
    content = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (root/'gallery.html').write_text(layout.replace('__DATA__',content))
