import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from random import Random

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


size = 512
colors = ['395076', 'b4513a', '84b6a4', '50818d', 'd3a453', 'e4a599', 'd4c6df',
          '405e4e', 'f6eee1', 'd1dbb2', '444454', 'c46575', 'f2be69', 'ece8dd']
backgrounds = ['efeae1', 'e4e9ec', 'f4e3db', 'd5dfe6', 'e1e6d9', 'eee6f0', 'f4f3ef',
               'dce5e4', 'e8d9c7', 'eaeaea']
names = ['NORA', 'ODE', 'LUNEA', 'RIKO', 'MOSS', 'AVEN', 'VELA', 'FORMA']


def rgb(code):
    return np.array(list(bytes.fromhex(code)), dtype=np.float32) / 255


def material(code, roughness=.42):
    mat = bpy.data.materials.new('finish')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*rgb(code)**2.2, 1)
    bsdf.inputs['Roughness'].default_value = roughness
    return mat


def label_material(rng, accent, path):
    paper = rng.choice(['fffaf1', 'fffcf2', 'f2ede1', 'efebe4', '202c39'])
    ink = '#fffaf1' if paper == '202c39' else '#202733'
    image = Image.new('RGB', (480, 480), '#' + paper)
    draw = ImageDraw.Draw(image)
    word = rng.choice(names)
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 86 if len(word) <= 4 else 68)
    small = ImageFont.truetype('DejaVuSans.ttf', 25)
    draw.text((240, 98), word, font=font, anchor='mm', fill=ink)
    draw.text((240, 172), rng.choice(['daily care', 'pure formula', 'studio series']),
              font=small, anchor='mm', fill=ink)
    draw.ellipse((185, 218, 295, 328), fill='#' + accent)
    draw.line((145, 282, 335, 282), fill=ink, width=3)
    draw.text((240, 396), rng.choice(['100 ml', '250 ml', 'N° 03', 'N° 01']),
              font=small, anchor='mm', fill=ink)
    image.save(path)
    mat = material(paper, .56)
    tree = mat.node_tree
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(path))
    tree.links.new(tex.outputs['Color'], tree.nodes['Principled BSDF'].inputs['Base Color'])
    return mat


def mesh(name, verts, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    return obj


def label(points, z, height, mat):
    n = len(points)
    verts = [(x, y, h) for h in (z, z + height) for x, y in points]
    faces = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    obj = mesh('paper', verts, faces, mat)
    uv = obj.data.uv_layers.new()
    for loop in obj.data.loops:
        i = loop.vertex_index
        uv.data[loop.index].uv = (i % n / (n - 1), i // n)
    return obj


def lathe(profile, mat):
    n = 96
    angles = np.arange(n) * (2 * math.pi / n)
    verts = [(r * math.sin(a), -r * math.cos(a), z) for z, r in profile for a in angles]
    faces = []
    for row in range(len(profile) - 1):
        for i in range(n):
            start = row * n + i
            end = row * n + (i + 1) % n
            faces.append((start, end, end + n, start + n))
    faces.extend([tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))])
    obj = mesh('bottle', verts, faces, mat)
    for poly in obj.data.polygons[:-2]:
        poly.use_smooth = True
    return obj


def product(kind, shape, rng, folder):
    body = material(rng.choice(colors), rng.uniform(.26, .55))
    paper = label_material(rng, rng.choice(colors[:8]), folder / 'label.png')
    if kind == 'box':
        w = shape.uniform(.50, 1.08)
        d = shape.uniform(.30, .65)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .5))
        box = bpy.context.object
        box.dimensions = w, d, 1
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        box.data.materials.append(body)
        edge = box.modifiers.new('fold', 'BEVEL')
        edge.width = shape.uniform(.005, .017)
        edge.segments = 4
        width = min(.67, w * rng.uniform(.65, .88))
        tag = label([(-width/2, -d/2-.001), (width/2, -d/2-.001)],
                    (.98-width)/2, width, paper)
        angle = rng.choice([-1, 1]) * rng.uniform(.14, .72)
        box.rotation_euler.z = tag.rotation_euler.z = angle
        cos, sin = abs(math.cos(angle)), abs(math.sin(angle))
        return [box, tag], w*cos + d*sin, d*cos + w*sin

    r = shape.uniform(.154, .298)
    h = shape.uniform(.54, .73)
    neck = r * shape.uniform(.41, .83)
    cap_z = shape.uniform(.82, .9)
    profile = [(0, .86*r), (.009, .95*r), (.024, .985*r), (.05, r), (h, r)]
    for t in np.linspace(0, 1, 12)[1:]:
        amount = .5 - .5 * math.cos(math.pi * t)
        profile.append((h + (cap_z - .025 - h) * t, r + (neck - r) * amount))
    profile.append((cap_z + .015, neck))
    bottle = lathe(profile, body)
    cap = material(rng.choice(['252831', 'ede6d9', 'fdfaf2', '474035', 'abb0b5']), .31)
    c = neck * 1.12
    lid = lathe([(cap_z, c*.96), (cap_z+.005, c), (.988, c), (.997, c*.98), (1, c*.93)], cap)
    angle = rng.uniform(-.48, .48)
    points = [((r+.001)*math.sin(a+angle), -(r+.001)*math.cos(a+angle))
              for a in np.linspace(-1.16, 1.16, 48)]
    height = min(2*r, h-.12)
    tag = label(points, .04+(h-height)/2, height, paper)
    return [bottle, lid, tag], 2*r, 2*r


def light(kind, pos, energy, width):
    bpy.ops.object.light_add(type=kind, location=pos)
    lamp = bpy.context.object
    lamp.rotation_euler = (-Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
    lamp.data.energy = energy
    if kind == 'SUN':
        lamp.data.angle = width
    else:
        lamp.data.shape = 'DISK'
        lamp.data.size = width
    return lamp


def frame(scene, path, resolution, samples, denoise):
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.filepath = str(path)
    scene.cycles.samples = samples
    scene.cycles.use_denoising = denoise
    bpy.ops.render.render(write_still=True)
    with Image.open(path) as image:
        return np.asarray(image.convert('RGBA'), dtype=np.float32) / 255


def render(idx, folder, threads):
    rng = Random(8390 + idx)
    kind = 'box' if idx % 2 == 0 else 'bottle'
    shape_id = idx // 10 * 2 + idx % 2
    shape = Random(13285 + shape_id)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.max_bounces = 2
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = idx
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = threads
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'AgX'
    scene.world = bpy.data.worlds.new('studio')
    scene.world.use_nodes = True
    ambient = scene.world.node_tree.nodes['Background'].inputs
    ambient['Color'].default_value = (1, 1, 1, 1)
    ambient['Strength'].default_value = .58

    objects, width, depth = product(kind, shape, rng, folder)
    tilt = rng.uniform(.21, .46)
    target = Vector((rng.uniform(-.038, .038), 0, .49))
    eye = Vector((0, -math.cos(tilt), math.sin(tilt)))
    bpy.ops.object.camera_add(location=target + 6*eye)
    camera = bpy.context.object
    scene.camera = camera
    camera.rotation_euler = (-eye).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type = 'ORTHO'
    span = math.cos(tilt) + depth * math.sin(tilt)
    camera.data.ortho_scale = max(span / rng.uniform(.56, .68), width + 1.04)
    side = rng.choice([-1, 1])
    reach = min(.49, (camera.data.ortho_scale - width)/2 - .16)
    direction = (side*rng.uniform(reach*.74, reach), -rng.uniform(.23, .59), 1)
    sun = light('SUN', direction, 2.2, rng.uniform(.16, .33))
    key = light('AREA', (side*1.6, -2, 2.3), 108, 1.9)
    rim = light('AREA', (-side*1.4, .9, 1.8), 28, 1.4)
    layer = frame(scene, folder/'product.png', size, 6, True)

    for obj in objects:
        obj.visible_camera = False
    key.hide_render = rim.hide_render = True
    scene.cycles.max_bounces = 0
    ambient['Strength'].default_value = 0
    scene.view_settings.view_transform = 'Raw'
    sun.data.energy = 2
    bpy.ops.mesh.primitive_plane_add(size=30)
    floor = bpy.context.object
    mat = material('ffffff')
    tree = mat.node_tree
    diffuse = tree.nodes.new('ShaderNodeBsdfDiffuse')
    tree.links.new(diffuse.outputs[0], tree.nodes['Material Output'].inputs['Surface'])
    floor.data.materials.append(mat)
    plate = frame(scene, folder/'light.png', size//2, 40, False)[:, :, 0]
    shade = np.clip(1 - plate / np.median(plate[:20]), 0, 1)
    shade = gaussian_filter(shade, 1.25)
    shade = np.asarray(Image.fromarray(shade).resize((size, size), Image.Resampling.BICUBIC))
    shade = np.clip(shade, 0, 1) * rng.uniform(.26, .43)

    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    tone = rng.choice(backgrounds)
    gradient = 1 - .026*(x*x+y*y) + side*.037*x - rng.uniform(.01, .07)*y
    grain = np.random.default_rng(idx).normal(0, rng.uniform(.0005, .004), (size, size))
    bg = rgb(tone) * (gradient + grain)[:, :, None]
    alpha = layer[:, :, 3:]
    obj = layer[:, :, :3] * alpha
    clean = obj + bg * (1 - alpha)
    mask = alpha[:, :, 0] > .01
    shade[mask] = 0
    reference = obj + bg * (1 - alpha) * (1 - shade[:, :, None])
    info = dict(id=idx, shape=shape_id, kind=kind, bg=tone, light_side=side, tilt=round(tilt, 3))
    return clean, mask, reference, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=650)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('scenes'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        for i in range(args.start, args.end, args.stride):
            split = 'train' if i < 500 else 'val' if i < 550 else 'test'
            dest = args.out / split / f'{i:04d}'
            if (dest/'scene.json').exists():
                continue
            start = time.monotonic()
            clean, mask, ref, info = render(i, Path(temp), args.threads)
            dest.mkdir(exist_ok=True, parents=True)
            for name, a in [('input', clean), ('mask', mask), ('target', ref)]:
                pixels = np.rint(np.clip(a, 0, 1) * 255).astype('uint8')
                Image.fromarray(pixels).save(dest / f'{name}.png')
            (dest/'scene.json').write_text(json.dumps(info))
            print('rendered', i, info['kind'], round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    main()
