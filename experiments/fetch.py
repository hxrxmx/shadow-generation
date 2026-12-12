import argparse
import hashlib
import io
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from studio import cache, root, surfaces, rooms


def download(url):
    request = Request(url, headers={'User-Agent':'ShadowGenerationStudentProject/1.0 (educational research)'})
    for k in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                return response.read()
        except OSError:
            if k == 2:
                raise
            time.sleep(2**k)


def mesh(item):
    key = item['id']
    folder = cache/'meshes'/key
    folder.mkdir(exist_ok=True, parents=True)
    names = ['visual_geometry.obj','visual_geometry.mtl','texture.png','data.json']
    if all((folder/name).exists() for name in names):
        return
    url = f'https://storage.googleapis.com/kubric-public/assets/GSO/{key}.tar.gz'
    with tarfile.open(fileobj=io.BytesIO(download(url)), mode='r:gz') as archive:
        for name in names:
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError(name)
            (folder/name).write_bytes(archive.extractfile(member).read())


def texture(key, panorama=False):
    dest = 'panoramas' if panorama else 'textures'
    path = cache/dest/(key+'.jpg')
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    files = json.loads(download('https://api.polyhaven.com/files/'+key))
    desc = files['tonemapped'] if panorama else files['Diffuse']['1k']['jpg']
    data = download(desc['url'])
    if hashlib.md5(data).hexdigest() != desc['md5']:
        raise ValueError(f'Ошибка загрузки {key}')
    path.write_bytes(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--textures-only',action='store_true')
    parser.add_argument('--desk',action='store_true')
    args = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(texture,surfaces))
        list(pool.map(lambda name: texture(name, panorama=True), rooms))
        if not args.textures_only:
            source = 'desk.json' if args.desk else 'objects.json'
            items = json.loads((root/source).read_text())
            list(pool.map(mesh, items))
