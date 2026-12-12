import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import get_cosine_schedule_with_warmup

from model import Inpainting, add_lora, save_lora
from shadows import read_scene


def cache_data(model, paths):
    items = []
    for i, folder in enumerate(paths, 1):
        image, mask = read_scene(folder)
        target = np.array(Image.open(folder / 'target.png').convert('RGB'))
        items.append(model.encode(image, mask, target))
        if i % 100 == 0:
            print('закодировано', i, flush=True)
    return [torch.cat(parts) for parts in zip(*items)]


def train(args):
    torch.manual_seed(2026)
    paths = sorted(p.parent for p in (args.data / 'train').glob('*/scene.json'))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError(f'Нет обучающих сцен в {args.data}')
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.cuda.get_device_properties(0)
    print(device.name, 'сцен', len(paths), 'батч', args.batch, flush=True)
    model = Inpainting(args.model, training=True)
    empty = model.embedding('')
    clean, cond, texts, weights = cache_data(model, paths)
    model.vae.cpu()
    model.text.cpu()
    torch.cuda.empty_cache()

    unet = model.unet
    add_lora(unet)
    unet.train()
    if device.total_memory < 20 * 1024**3:
        unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    print('параметров LoRA', sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    schedule = get_cosine_schedule_with_warmup(opt, min(30, args.steps // 10), args.steps)
    accum = 4 // args.batch
    checkpoints = {max(1, args.steps // 5), max(1, args.steps // 2), args.steps}
    started = time.monotonic()
    order = []
    recent = []
    with (args.out / 'loss.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['step', 'loss', 'lr', 'seconds'])
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            total = 0.
            for _ in range(accum):
                while len(order) < args.batch:
                    order.extend(torch.randperm(len(paths)).tolist())
                ids, order = order[:args.batch], order[args.batch:]
                z = clean[ids]
                noise = torch.randn_like(z)
                t = torch.randint(0, model.noise.config.num_train_timesteps, (len(ids),), device='cuda')
                noisy = model.noise.add_noise(z, noise, t)
                inp = torch.cat([noisy, cond[ids]], dim=1)
                drop = torch.rand(len(ids), 1, 1, device='cuda') < .1
                prompt = torch.where(drop, empty, texts[ids])
                pred = unet(inp, t, encoder_hidden_states=prompt).sample
                error = (pred.float() - noise.float()).square().mean(1, keepdim=True)
                w = weights[ids]
                loss = (error*w).sum() / w.sum() / accum
                loss.backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            lr = opt.param_groups[0]['lr']
            opt.step()
            schedule.step()
            recent.append(total.item())
            elapsed = time.monotonic() - started
            writer.writerow([step, recent[-1], lr, round(elapsed, 2)])
            f.flush()
            if step in checkpoints:
                save_lora(unet, args.out / f'lora-{step:04d}.safetensors')
            if step % 25 == 0 or step in (1, args.steps):
                print(step, 'loss', round(np.mean(recent[-25:]), 5),
                      'сек', round(elapsed), 'память ГБ', round(torch.cuda.max_memory_allocated()/1e9, 2),
                      flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('scenes'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path, default=Path('checkpoints'))
    parser.add_argument('--batch', type=int, choices=[1, 2, 4], default=1)
    parser.add_argument('--steps', type=int, default=750)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--limit', type=int)
    train(parser.parse_args())
