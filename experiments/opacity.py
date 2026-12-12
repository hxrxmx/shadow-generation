import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from studio import cache, root

size = 128


def block(inp, out):
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, padding=1, bias=False), nn.GroupNorm(4, out), nn.SiLU(),
        nn.Conv2d(out, out, 3, padding=1, bias=False), nn.GroupNorm(4, out), nn.SiLU(),
    )


class ShadowNet(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.down = nn.ModuleList([block(channels, 16), block(16, 32), block(32, 48), block(48, 64)])
        self.middle = block(64, 96)
        self.up = nn.ModuleList([block(160, 64), block(112, 48), block(80, 32), block(48, 16)])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        features = []
        for layer in self.down:
            x = layer(x)
            features.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.middle(x)
        for layer, skip in zip(self.up, reversed(features)):
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = layer(torch.cat([skip, x], dim=1))
        return .52 * torch.sigmoid(self.out(x) - 2)


def features(mask):
    # Все примеры разворачиваются так, чтобы тень падала вправо.
    y, x = np.where(mask)
    cx = (x.max()+x.min()) / 2
    h = np.ptp(y) + 1
    small = Image.fromarray(mask.astype('uint8')*255).resize((size,size), Image.Resampling.BOX)
    grid = (np.arange(size, dtype='float32')+.5) * (512/size) - .5
    u, v = np.meshgrid((grid-cx)/h, (y.max()-grid)/h)
    return np.stack([np.asarray(small, dtype='float32')/255, u.clip(-2,2), v.clip(-2,2)])


def apply(image, mask, alpha):
    alpha = np.where(mask, 0, np.clip(alpha, 0, .52))
    return np.rint(image * (1 - alpha[..., None])).astype('uint8')


def restore(path, device, diffusion=False):
    net = ShadowNet(5 if diffusion else 3)
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


def diffuse(target):
    # Косинусное расписание. Часть батча стартует с чистого шума.
    theta = torch.rand(len(target), 1, 1, 1, device=target.device)
    theta = (theta/.88).clamp(max=1) * (torch.pi/2)
    noisy = theta.cos() * (target/.25) + theta.sin() * torch.randn_like(target)
    return noisy, theta.cos().expand_as(noisy)


def sample(net, features, seed, steps, count):
    rng = torch.Generator(device=features.device).manual_seed(seed)
    z = torch.randn((count, 1, size, size), device=features.device, generator=rng)
    features = features.expand(count, -1, -1, -1)
    angles = torch.linspace(torch.pi/2, 0, steps+1, device=features.device)
    for t, prev in zip(angles[:-1], angles[1:]):
        inp = torch.cat([features,z,t.cos().expand_as(z)],dim=1)
        clean = net(inp) * (1-features[:, :1])
        noise = (z - t.cos()*(clean/.25)) / t.sin()
        z = prev.cos()*(clean/.25) + prev.sin()*noise
    return z.mean(0, keepdim=True)*.25


@torch.inference_mode()
def predict(net, mask, side, seed=None, steps=8, count=1):
    aligned = mask if side == 1 else mask[:, ::-1]
    inp = torch.from_numpy(features(aligned)).to(next(net.parameters()).device)
    small = net(inp[None]) if seed is None else sample(net, inp[None], seed, steps, count)
    alpha = F.interpolate(small, size=mask.shape, mode='bilinear', align_corners=False)[0,0]
    alpha = (alpha - .003).clamp(min=0).cpu().numpy()
    return alpha if side == 1 else alpha[:, ::-1]


def training_pair(folder):
    info = json.loads((folder/'scene.json').read_text())
    mask = np.array(Image.open(folder/'mask.png')) > 127
    before = np.array(Image.open(folder/'input.png'), dtype='float32').sum(2)
    after = np.array(Image.open(folder/'target.png'), dtype='float32').sum(2)
    alpha = (before-after)/np.maximum(before,1)
    if info['light_side'] > 0:
        mask = mask[:, ::-1]
        alpha = alpha[:, ::-1]
    x = features(mask)
    target = Image.fromarray(alpha).resize((size,size), Image.Resampling.BOX)
    return x, np.array(target)[None]


def train(args):
    torch.manual_seed(2026)
    paths = sorted((root.parent/'scenes/train').glob('*/scene.json'))
    if args.scans:
        paths += sorted((cache/'scans/train').glob('*/scene.json'))
    print('сцен',len(paths), flush=True)
    examples = [training_pair(p.parent) for p in paths]
    inputs, targets = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*examples)]
    net = ShadowNet(5 if args.diffusion else 3).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0015, total_steps=args.steps, pct_start=.08)
    args.out.mkdir(exist_ok=True, parents=True)
    print('параметров',sum(p.numel() for p in net.parameters()),flush=True)
    with (args.out/'loss.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['step','loss'])
        for step in range(1,args.steps+1):
            ids = torch.randint(len(inputs), (16,),device='cuda')
            x, y = inputs[ids], targets[ids]
            if args.diffusion:
                noisy, time = diffuse(y)
                x = torch.cat([x, noisy, time], dim=1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = net(x.contiguous(memory_format=torch.channels_last))
            # Не штрафуем предсказание под непрозрачным товаром.
            weight = (1-x[:, :1]) * (1 + 2*y)
            error = pred.float() - y
            loss = (weight * (error.square() + .04 * error.abs())).mean()
            loss.backward()
            opt.step()
            schedule.step()
            if step % 20 == 0:
                writer.writerow([step, loss.item()])
            if step % 200 == 0 or step == args.steps:
                print(step, float(loss), flush=True)
            if step in [args.steps//2, args.steps]:
                params = {k: v.cpu().contiguous() for k,v in net.state_dict().items()}
                save_file(params, str(args.out/f'shadow-{step}.safetensors'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scans', action='store_true')
    parser.add_argument('--diffusion', action='store_true')
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--out', type=Path, default=cache/'net')
    train(parser.parse_args())
