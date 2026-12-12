import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from random import Random

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image
from scipy.ndimage import gaussian_filter

from studio import root, cache, surfaces, backdrop

sys.path.insert(0, str(root.parent))
from data.render import frame, light, material


def import_scan(name, yaw, lie=None):
    path = cache / 'meshes' / name / 'visual_geometry.obj'
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis='Y', up_axis='Z')
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if lie:
        # У части сканов диск стоит на ребре, а гарнитура подвешена за дужку.
        obj.rotation_euler['xyz'.index(lie)] = math.pi/2
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    obj.rotation_euler.z = yaw
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    verts = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get('co', verts.ravel())
    center = (verts.max(0) + verts.min(0))/2
    center[2] = verts[:, 2].min()
    verts -= center
    verts /= np.ptp(verts, axis=0).max()
    obj.data.vertices.foreach_set('co', verts.ravel())
    obj.data.update()
    bpy.ops.object.shade_smooth()
    for mat in obj.data.materials:
        bsdf = mat.node_tree.nodes.get('Principled BSDF')
        if bsdf:
            bsdf.inputs['Roughness'].default_value = .58
            bsdf.inputs['Specular IOR Level'].default_value = .16
    return obj, verts.T


def render(asset, idx, view, tmp, threads, gpu):
    rng = Random(20923 + 31*idx + view)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    if gpu:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type == 'CUDA'
        scene.cycles.device = 'GPU'
    scene.cycles.max_bounces = 2
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 100*idx + view
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = threads
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world = bpy.data.worlds.new('studio')
    scene.world.use_nodes = True
    ambient = scene.world.node_tree.nodes['Background'].inputs
    ambient['Color'].default_value = (1, 1, 1, 1)
    ambient['Strength'].default_value = .72

    angle = rng.uniform(-.7, .7) + (view % 4)*math.pi/2
    obj, (x, y, z) = import_scan(asset['id'], angle, asset.get('lie'))
    tilt = rng.uniform(.26, .53)
    if z.max() < .4:
        tilt += .16
    s, c = math.sin(tilt), math.cos(tilt)
    up = y*s + z*c
    side = 1 if (idx + view) % 2 else -1
    dx = side * rng.uniform(.29, .53)
    dy = -rng.uniform(.22, .58)
    sx, sy = x - dx*z, (y - dy*z)*s

    # Оставляем запас с той стороны, куда падает тень.
    x0 = (min(x.min(), sx.min()) + max(x.max(), sx.max())) * .25
    y0 = (up.min()+up.max()) * .5
    span = max(np.ptp(x)/.72, np.ptp(up)/rng.uniform(.56, .68),
               abs(sx - x0).max()/.44, abs(sy - y0).max()/.44,
               abs(x-x0).max()/.44)
    eye = Vector((0, -c, s))
    target = Vector((x0, s*y0, c*y0))
    bpy.ops.object.camera_add(location=target + 6*eye)
    cam = bpy.context.object
    cam.rotation_euler = (-eye).to_track_quat('-Z','Y').to_euler()
    scene.camera = cam
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = float(span)

    sun = light('SUN', (dx, dy, 1), 1.65, rng.uniform(.16,.3))
    key = light('AREA', (1.5*side, -2, 2.5), 86, 2.1)
    fill = light('AREA', (-1.6*side, .6, 2), 36, 1.8)
    product = frame(scene, tmp/'item.png', 512, 6, True)

    obj.visible_camera = False
    key.hide_render = fill.hide_render = True
    ambient['Strength'].default_value = 0
    scene.cycles.max_bounces = 0
    scene.view_settings.view_transform = 'Raw'
    scene.view_settings.look = 'None'
    sun.data.energy = 2
    bpy.ops.mesh.primitive_plane_add(size=24)
    floor = bpy.context.object
    mat = material('ffffff')
    nodes = mat.node_tree.nodes
    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    mat.node_tree.links.new(diffuse.outputs[0], nodes['Material Output'].inputs['Surface'])
    floor.data.materials.append(mat)
    plate = frame(scene, tmp/'shadow.png', 256, 40, False)[..., 0]
    shade = np.clip(1 - plate/np.median(plate[:20]), 0, 1)
    shade = gaussian_filter(shade, 1.1)
    shade = np.asarray(Image.fromarray(shade).resize((512,512), Image.Resampling.BICUBIC))
    shade = shade.clip(0,1)*rng.uniform(.30,.45)

    surface = (idx + 5*view + idx//16*3) % len(surfaces)
    wall = view%3 != 1 and not asset.get('desk')
    bg = backdrop(surface, side, 31*idx+view, wall=wall)
    alpha = product[..., 3:]
    mask = alpha[..., 0] > .01
    clean = product[..., :3]*255*alpha + bg*(1-alpha)
    shade[mask] = 0
    ref = clean * (1 - shade[..., None])
    info = dict(**asset, view=view, surface=surfaces[surface], light_side=side,
                angle=round(angle,4), tilt=round(tilt,4))
    return clean, mask, ref, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids', nargs='+', type=int)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--desk', action='store_true')
    parser.add_argument('--views', type=int)
    parser.add_argument('--split', choices=['train','val','test'])
    args = parser.parse_args()
    source = 'desk.json' if args.desk else 'objects.json'
    assets = json.loads((root/source).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for i in args.ids or range(len(assets)):
            item = assets[i]
            if args.desk:
                item['desk'] = True
                i += 96
            if args.split and args.split != item['split']:
                continue
            count = 6 if item['split']=='train' else 4
            for view in range(args.views or count):
                dataset = 'desk' if args.desk else 'scans'
                folder = cache/dataset/item['split']/f'{i*10 + view:04d}'
                if (folder/'scene.json').exists():
                    continue
                image, mask, ref, info = render(item,i,view,Path(tmp),args.threads,args.gpu)
                folder.mkdir(parents=True,exist_ok=True)
                for key, arr in [('input',image),('target',ref),('mask',mask*255)]:
                    Image.fromarray(np.rint(arr.clip(0,255)).astype('uint8')).save(folder/(key+'.png'))
                (folder/'scene.json').write_text(json.dumps(info))
                print('done',i,view,item['id'],flush=True)


if __name__ == '__main__':
    main()
