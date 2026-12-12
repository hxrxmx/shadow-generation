import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull

from opacity import features, size


def silhouette(points):
    hull = ConvexHull(points)
    im = Image.new("L",(512,512))
    ImageDraw.Draw(im).polygon([tuple(p) for p in points[hull.vertices]],fill=255)
    return im


def flat_items(count, seed=1021):
    """Учебные пары для тонких предметов. Размеры задаются в долях длинной стороны."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        depth = rng.uniform(.26,.86)
        height = rng.uniform(.035,.18)
        angle = rng.uniform(0,np.pi)
        tilt = rng.uniform(.35,.91)
        c,s = np.cos(angle),np.sin(angle)
        phase = np.linspace(0,2*np.pi,96,endpoint=False)
        unit = np.stack([np.cos(phase),np.sin(phase)],1)
        radius = rng.uniform(.025,.12)
        # Углы скруглены, а у части предметов круглая опора.
        footprint = unit*.5 if rng.random()<.14 else (
            np.sign(unit)*(np.array([.5,depth*.5])-radius) + radius*unit)
        base = footprint @ np.array([[c,s],[-s,c]]) * [1,np.sin(tilt)]
        top = base - [0,height*np.cos(tilt)]
        cast = base + height*np.array([rng.uniform(.29,.55),-np.sin(tilt)*rng.uniform(.21,.60)])
        item = np.vstack([base,top])
        shadow = np.vstack([base,cast])
        center = (item.max(0)+item.min(0))/2
        scale = rng.uniform(270,368)/np.ptp(item,axis=0).max()
        pos = np.array([256,256])+rng.uniform(-20,20,2)
        mask = np.asarray(silhouette((item-center)*scale+pos)) > 127
        plate = silhouette((shadow-center)*scale+pos)
        blur = max(1.7,scale*height*rng.uniform(.045,.1))
        alpha = np.asarray(plate.filter(ImageFilter.GaussianBlur(blur))).astype('float32')
        alpha *= rng.uniform(.30,.45)/255
        alpha[mask] = 0
        layer = Image.fromarray(alpha).resize((size,size),Image.Resampling.BOX)
        yield features(mask),np.array(layer)[None]
