import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from opacity import ShadowNet, features, size, diffuse, apply
from studio import root, cache


def small(array):
    img = Image.fromarray(array.astype('float32'))
    return np.asarray(img.resize((size, size), Image.Resampling.BOX))


def encode(image, mask, tone):
    x = features(mask)
    if tone:
        # Яркость только внутри товара. Фактура стола в сеть не попадает.
        gray = np.asarray(Image.fromarray(image).convert('L'),dtype='float32')
        diff = (gray - gray[mask].mean())/80
        x = np.concatenate([x, small(diff.clip(-2,2)*mask)[None]])
    return x


def pair(folder):
    image = np.array(Image.open(folder/'input.png').convert('RGB'))
    mask = np.array(Image.open(folder/'mask.png')) > 127
    ref = np.array(Image.open(folder/'target.png').convert('RGB'))
    before = image.sum(2,dtype='float32')
    alpha = (before-ref.sum(2,dtype='float32')) / np.maximum(1,before)
    if json.loads((folder/'scene.json').read_text())['light_side'] > 0:
        image,mask,alpha = (item[:, ::-1] for item in (image,mask,alpha))
    return encode(image,mask,True), small(alpha)[None]


def targets(x, y):
    # На границе часть ячейки 4 × 4 закрыта. Нули внутри маски не должны разбавлять тень.
    free = 1 - x[:, :1]
    y = (y / free.clamp(min=.05)).clamp(0, .52)
    # Даём интерполяции запас в одну ячейку с внутренней стороны контура.
    edge = F.max_pool2d(free,3,1,1) > 0
    y = torch.where(free > 0, y, F.max_pool2d(y,3,1,1))
    w = edge * (.35 + .65*free) * (1 + 2*y)
    return y, w


def train(args):
    torch.manual_seed(2026)
    folders = [args.data/'scenes/train',args.data/'experiments/cache/scans/train']
    paths = [p.parent for d in folders for p in sorted(d.glob('*/scene.json'))]
    if len(paths) != 860:
        raise ValueError(f'В обучении {len(paths)} сцен из 860')
    with ThreadPoolExecutor(4) as pool:
        examples = list(pool.map(pair, paths))
    if args.flat:
        from flat import flat_items
        examples = [(x[:3],y) for x,y in examples]
        examples.extend(flat_items(args.flat))
    inputs, target = [torch.from_numpy(np.stack(rows)).cuda() for rows in zip(*examples)]
    target, weight = targets(inputs,target)
    print('сцен',len(inputs), 'признаки', inputs.shape, flush=True)
    modes = args.modes or (['flat','flat-ddim'] if args.flat else ['edge','tone','edge-ddim','tone-ddim'])
    for mode in modes:
        torch.manual_seed(2026)
        diffusion = 'ddim' in mode
        steps = args.steps or (1800 if diffusion else 1200)
        channels = 4 if 'tone' in mode else 3
        net = ShadowNet(channels+2*diffusion).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0015, total_steps=steps, pct_start=.08)
        args.out.mkdir(exist_ok=True,parents=True)
        with (args.out/(mode+'.csv')).open('w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['step','loss'])
            for step in range(1,steps+1):
                ids = torch.randint(len(inputs),(16,),device='cuda')
                x, y = inputs[ids,:channels], target[ids]
                if diffusion:
                    z, t = diffuse(y)
                    x = torch.cat([x,z,t],1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = net(x.contiguous(memory_format=torch.channels_last))
                diff = pred.float()-y
                loss = (weight[ids] * (diff.square()+.04*diff.abs())).mean()
                loss.backward()
                opt.step()
                sched.step()
                if step%20==0:
                    writer.writerow([step,float(loss)])
                if step%300==0:
                    print(mode,step,round(float(loss),6),flush=True)
            params = {name:t.cpu().contiguous() for name,t in net.state_dict().items()}
            save_file(params,str(args.out/(mode+'.safetensors')))


def sample(net, cond, seed, steps, count, paired=False, temperature=1.):
    device = cond.device
    rng = torch.Generator(device=device).manual_seed(seed)
    n = count//2 if paired else count
    z = torch.randn((n,1,size,size),generator=rng,device=device) * temperature
    if paired:
        # У каждой стартовой карты есть пара с противоположным шумом.
        z = torch.cat([z, -z],dim=0)
    cond = cond.expand(count,-1,-1,-1)
    visible = F.max_pool2d(1-cond[:,:1],3,1,1)>0
    angles = torch.linspace(torch.pi/2,0,steps+1,device=device)
    for t, prev in zip(angles[:-1],angles[1:]):
        x = torch.cat([cond,z,t.cos().expand_as(z)],dim=1)
        clean = net(x) * visible
        noise = (z - t.cos()*(clean/.25)) / t.sin()
        z = prev.cos()*(clean/.25) + prev.sin()*noise
    return z.mean(0, keepdim=True)*.25


def object_light(image, mask):
    """Грубая оценка по яркости двух половин предмета на однотонном фоне."""
    y,x = np.where(mask)
    left = x <= np.median(x)
    if left.all():
        return 'left'
    color = image[y,x].mean(axis=1)
    return 'left' if color[left].mean() >= color[~left].mean() else 'right'


def predictor(mode, device, folder=cache/'contact', steps=8, count=4, paired=False, temperature=1.):
    from shadows import direction
    tone = 'tone' in mode
    diffusion = 'ddim' in mode
    net = ShadowNet(3+int(tone)+2*diffusion)
    net.load_state_dict(load_file(str(folder/(mode+'.safetensors'))))
    net.to(device).eval()

    @torch.inference_mode()
    def run(image,mask,seed,light=None):
        if light == 'product':
            light = object_light(image,mask)
        flip = direction(image,mask) < 0 if light is None else light == 'right'
        im, m = (image[:,::-1], mask[:,::-1]) if flip else (image,mask)
        x = torch.from_numpy(encode(im,m,tone))[None].to(device)
        alpha = sample(net,x,seed,steps,count,paired,temperature) if diffusion else net(x)
        alpha = F.interpolate(alpha,size=mask.shape,mode='bilinear',align_corners=False)[0,0]
        alpha = (alpha-.003).clamp(min=0).cpu().numpy()
        return apply(image,mask,alpha[:,::-1] if flip else alpha)
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path, default=root.parent)
    parser.add_argument('--modes',nargs='+',choices=['edge','tone','edge-ddim','tone-ddim','flat','flat-ddim'])
    parser.add_argument('--steps',type=int)
    parser.add_argument('--flat',type=int,default=0)
    parser.add_argument('--out',type=Path,default=cache/'contact')
    args = parser.parse_args()
    if args.modes and any(m.startswith('flat') != bool(args.flat) for m in args.modes):
        parser.error('Для flat и flat-ddim задай число дополнительных примеров через --flat')
    train(args)
