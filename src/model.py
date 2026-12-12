import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, DPMSolverMultistepScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import CLIPTextModel, CLIPTokenizer

from shadows import composite, condition


model_id = 'stable-diffusion-v1-5/stable-diffusion-inpainting'
revision = '8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'


def add_lora(unet):
    config = LoraConfig(
        r=8, lora_alpha=8, init_lora_weights='gaussian',
        target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'],
    )
    unet.add_adapter(config)
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()


def save_lora(unet, path):
    state = get_peft_model_state_dict(unet)
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(path))


def load_lora(unet, path):
    weights = load_file(str(path))
    if not getattr(unet, 'peft_config', None):
        add_lora(unet)
    if weights.keys() != get_peft_model_state_dict(unet).keys():
        raise ValueError(f'Чекпоинт {path} не подходит к U-Net')
    set_peft_model_state_dict(unet, weights)
    unet.eval()


class Inpainting:
    def __init__(self, model_dir=None, training=False, guidance=1.0, strength=.85):
        if not 0 < strength <= 1:
            raise ValueError('strength должен быть в интервале (0, 1]')
        self.guidance = guidance
        self.strength = strength
        root = str(model_dir) if model_dir else model_id
        common = {} if model_dir else dict(revision=revision)
        params = dict(**common, variant='fp16', use_safetensors=True, torch_dtype=torch.float16)
        self.tokenizer = CLIPTokenizer.from_pretrained(root, subfolder='tokenizer', **common)
        self.text = CLIPTextModel.from_pretrained(root, subfolder='text_encoder', **params)
        self.vae = AutoencoderKL.from_pretrained(root, subfolder='vae', **params)
        self.unet = UNet2DConditionModel.from_pretrained(root, subfolder='unet', **params)
        self.noise = DDPMScheduler.from_pretrained(root, subfolder='scheduler', **common)
        self.sampler = DPMSolverMultistepScheduler.from_config(self.noise.config)
        self.text.requires_grad_(False).eval().cuda()
        self.vae.requires_grad_(False).eval().cuda()
        self.unet.requires_grad_(False).eval()
        self.dtype = torch.bfloat16 if training else torch.float16
        self.unet.to('cuda', self.dtype)
        self.prompts = {}

    @torch.no_grad()
    def embedding(self, prompt):
        if prompt not in self.prompts:
            tokens = self.tokenizer(prompt, max_length=self.tokenizer.model_max_length,
                                    padding='max_length', truncation=True, return_tensors='pt')
            self.prompts[prompt] = self.text(tokens.input_ids.cuda())[0].to(self.dtype)
        return self.prompts[prompt]

    @torch.no_grad()
    def encode(self, image, mask, target=None):
        zone, prompt = condition(image, mask)
        area = torch.from_numpy(zone).cuda().float()[None, None]
        inp = torch.from_numpy(image).cuda().permute(2, 0, 1)[None] / 127.5 - 1
        masked = inp * (1 - area)
        if target is not None:
            ref = torch.from_numpy(target).cuda().permute(2, 0, 1)[None] / 127.5 - 1
            masked = torch.cat([masked, ref])
        posterior = self.vae.encode(masked.half()).latent_dist
        codes = posterior.mode() * self.vae.config.scaling_factor
        small = F.interpolate(area, size=codes.shape[2:], mode='nearest')
        cond = torch.cat([small, codes[:1]], 1).to(self.dtype)
        context = self.embedding(prompt)
        if target is None:
            return zone, cond, context
        shadow = (inp - ref).mean(1, keepdim=True).clamp(min=0)
        weight = .06 + area + 4 * (shadow / .5).clamp(max=1)
        weight = F.avg_pool2d(weight, 8)
        return codes[1:].to(self.dtype), cond, context, weight

    @torch.inference_mode()
    def predict(self, image, mask, seed, steps=18):
        zone, cond, context = self.encode(image, mask)
        texts = torch.cat([self.embedding(''), context]) if self.guidance != 1 else context
        generator = torch.Generator(device='cuda').manual_seed(seed)
        z = torch.randn((1, 4, *cond.shape[2:]), generator=generator, device='cuda', dtype=self.dtype)
        self.sampler.set_timesteps(steps, device='cuda')
        start = steps - max(1, int(steps * self.strength))
        timesteps = self.sampler.timesteps[start:]
        if start:
            # Старт с зашумлённого входа помогает сохранить однотонный фон.
            x = torch.from_numpy(image).cuda().permute(2, 0, 1)[None] / 127.5 - 1
            clean = self.vae.encode(x.half()).latent_dist.mode() * self.vae.config.scaling_factor
            self.sampler.set_begin_index(start)
            z = self.sampler.add_noise(clean, z, timesteps[:1])
        else:
            z = z * self.sampler.init_noise_sigma
        for t in timesteps:
            latent = self.sampler.scale_model_input(z, t)
            inp = torch.cat([latent, cond], 1)
            if self.guidance != 1:
                inp = inp.repeat(2, 1, 1, 1)
            noise = self.unet(inp, t, encoder_hidden_states=texts).sample
            if self.guidance != 1:
                uncond, pred = noise.chunk(2)
                noise = uncond + self.guidance * (pred - uncond)
            z = self.sampler.step(noise, t, z).prev_sample
        pixels = self.vae.decode(z.half() / self.vae.config.scaling_factor).sample
        generated = (pixels[0].permute(1, 2, 0).float() * 127.5 + 127.5).clamp(0, 255)
        return composite(image, generated.cpu().numpy(), mask, zone)
