"""Validated original foreground/background and SD3 latent refinement stages."""
import torch
from PIL import Image, ImageEnhance
from ..utils.img_utils import raster_box, mask_for, replace, object_prompt

def normalize_latent(latent, mask):
    """Original latent normalization, guarded for empty/tiny raster regions."""
    mask = mask.expand_as(latent).bool()
    channels = latent.shape[0]
    inside = latent[mask].view(channels, -1)
    outside = latent[~mask].view(channels, -1)
    if inside.shape[1] < 2 or outside.shape[1] < 2:
        return latent
    mean_in, mean_out = inside.mean(1, keepdim=True), outside.mean(1, keepdim=True)
    std_in = inside.std(1, keepdim=True).clamp(min=1e-6)
    std_out = outside.std(1, keepdim=True).clamp(min=1e-6)
    final_std, final_mean = std_in * .2 + std_out * .8, mean_in * .2 + mean_out * .8
    result = latent.clone()
    result[mask] = ((inside - mean_in) / std_in * final_std + final_mean).flatten()
    result[~mask] = ((outside - mean_out) / std_out * final_std + final_mean).flatten()
    return result


@torch.inference_mode()
def generate_image(image, boxes, labels, inpaint, img2img, bank, settings, count, rng):
    """PIL outputs, prompts, and exact GT crop replacement provenance."""
    style, negative = settings['target_prompt'], settings['negative_prompt']
    pasted = [image.copy() for _ in range(count)]
    requested = rng.random() < settings['tgt_obj_rate']
    replacements, replacement_info = [], {'requested': requested, 'used': False}
    if requested:
        replacements, replacement_info = bank.select(
            labels[-1], image.crop(raster_box(boxes[-1], image.size)), inpaint, count, rng)
    for index, (box, label) in enumerate(zip(boxes, labels)):
        crop = image.crop(raster_box(box, image.size))
        foreground = mask_for([box], image.size, True).resize((512, 512))
        if replacements and index == len(boxes) - 1:
            for variant, replacement in enumerate(replacements):
                replacement = ImageEnhance.Contrast(replacement).enhance(1.5)
                replacement = ImageEnhance.Sharpness(replacement).enhance(1.5)
                replace(pasted[variant], box, replacement)
            continue
        if index == 0:
            foreground_image = replace(Image.new('RGB', image.size, 'white'), box, crop)
            kwargs = dict(prompt=style + label, image=foreground_image.resize((512, 512)),
                          mask_image=foreground, num_images_per_prompt=count, negative_prompt=negative)
        else:
            kwargs = dict(prompt=[style + label] * count, image=[item.resize((512, 512)) for item in pasted],
                          mask_image=[foreground] * count, negative_prompt=[negative] * count)
        generated = inpaint(**kwargs, height=512, width=512,
                            strength=settings['fg_inpainting_strength'], guidance_scale=7.5).images
        for variant, output in enumerate(generated):
            resized = output.resize(image.size)
            replace(pasted[variant], box, resized.crop(raster_box(box, image.size)))
    background = mask_for(boxes, image.size, False)
    background = inpaint.mask_processor.blur(background, blur_factor=min(image.size) * .05)
    latents = inpaint(prompt=[style + 'background'] * count,
                      negative_prompt=[negative] * count,
                      image=[item.resize((512, 512)) for item in pasted],
                      mask_image=[background.resize((512, 512))] * count,
                      height=512, width=512, strength=settings['bg_inpainting_strength'],
                      guidance_scale=7.5, return_dict=False, output_type='latent')[0]
    if replacements:
        target_mask = mask_for([boxes[-1]], image.size, True).resize((64, 64))
        tensor_mask = inpaint.mask_processor.preprocess(target_mask)[0].to(latents.device)
        latents = torch.stack([normalize_latent(latent, tensor_mask) for latent in latents])
    prompt = object_prompt(style, labels)
    outputs = img2img(prompt=[prompt] * count, prompt_2=[prompt] * count,
                     prompt_3=[prompt] * count, negative_prompt=[negative] * count,
                     image=latents, strength=.3, guidance_scale=8.).images
    return [output.resize(image.size) for output in outputs], [prompt, prompt], replacement_info


def inpaint_da(image, inpainting_pipe, img2img_pipe, bboxes, labels, tgt_prompt,
               negative_prompt, bank, rng, fg_inpainting_strength=0.4,
               bg_inpainting_strength=0.6, tgt_obj_rate=0.5):
    """One generated-image transaction around the validated artistic runtime."""
    settings = {"target_prompt": tgt_prompt, "negative_prompt": negative_prompt,
        "fg_inpainting_strength": fg_inpainting_strength, "bg_inpainting_strength": bg_inpainting_strength,
        "tgt_obj_rate": tgt_obj_rate}
    outputs, prompts, replacement = generate_image(image, bboxes, labels, inpainting_pipe,
                                                  img2img_pipe, bank, settings, 1, rng)
    return outputs[0], {"prompt": prompts[0], "prompt_3": prompts[1], "target_replacement": replacement}


def layout_aware_prompt(bboxes_norm, labels):
    """Fixed local coordinate description replacing the original API prompt call."""
    return "; ".join(f"{label} at [{box[0]:.3f}, {box[1]:.3f}, {box[2]:.3f}, {box[3]:.3f}]"
                     for box, label in zip(bboxes_norm, labels))


def img_latent_norm(latent, refer_latent, direct=False, alpha=0.25, beta=0.25):
    if direct:
        return latent * alpha + refer_latent * (1 - alpha)
    channels = latent.shape[0]
    mean_ori = latent.view(channels, -1).mean(dim=1, keepdim=True)
    std_ori = latent.view(channels, -1).std(dim=1, keepdim=True).clamp(min=1e-6)
    mean_tgt = refer_latent.view(channels, -1).mean(dim=1, keepdim=True)
    std_tgt = refer_latent.view(channels, -1).std(dim=1, keepdim=True).clamp(min=1e-6)
    final_std = std_ori * alpha + std_tgt * (1 - alpha)
    final_mean = mean_ori * beta + mean_tgt * (1 - beta)
    tmp = (latent.view(channels, -1) - mean_ori) / std_ori * final_std + final_mean
    return tmp.view(latent.shape)


def inpaint_da_road(ori_image, refer_image, inpainting_pipe, img2img_pipe, bboxes, labels,
                    tgt_prompt=None, negative_prompt=None, bg_inpainting_strength=0.6,
                    guidance_scale=7.5, gen_img_num=1):
    """Original road reference pipeline; PIL sizes retain the original call values."""
    import numpy as np
    bboxes_norm = bboxes / np.array([ori_image.width, ori_image.height, ori_image.width, ori_image.height])
    bg_mask = mask_for(bboxes, ori_image.size, False)
    latents = inpainting_pipe(
        prompt=tgt_prompt + 'background without cars or people', negative_prompt=negative_prompt,
        image=ori_image.resize((512, 1024)), mask_image=bg_mask.resize((512, 1024)),
        height=512, width=1024, strength=bg_inpainting_strength,
        guidance_scale=guidance_scale, num_images_per_prompt=gen_img_num, output_type="latent").images
    refer_latent = inpainting_pipe(
        prompt='', image=refer_image.resize((512, 1024)),
        mask_image=mask_for([], (1024, 512), True), height=512, width=1024,
        num_inference_steps=1, output_type="latent").images[0]
    normed_latents = [img_latent_norm(latent, refer_latent) for latent in latents]
    prompt = object_prompt(tgt_prompt, labels)
    prompt_3 = tgt_prompt + 'image with ' + layout_aware_prompt(bboxes_norm, labels)
    outputs = img2img_pipe(
        prompt=[prompt for _ in range(gen_img_num)], prompt_2=[prompt for _ in range(gen_img_num)],
        prompt_3=[prompt_3 for _ in range(gen_img_num)], negative_prompt=[negative_prompt for _ in range(gen_img_num)],
        image=normed_latents, strength=0.25, guidance_scale=8).images
    outputs = [output.resize(ori_image.size) for output in outputs]
    return outputs[0], {"prompt": prompt, "prompt_3": prompt_3}
