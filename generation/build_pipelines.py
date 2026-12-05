"""Original local-only SD3.5 loader (fp16 CLIP/transformer/VAE; int8 T5)."""
from pathlib import Path
import torch

def build_sd3_pipeline(model_path: Path, process_bar=False):
    """Original fp16 CLIP/transformer/VAE and 8-bit T5, local files only."""
    from diffusers import (AutoencoderKL, SD3Transformer2DModel,
                           StableDiffusion3Img2ImgPipeline, StableDiffusion3InpaintPipeline)
    from transformers import (BitsAndBytesConfig, CLIPTextModelWithProjection,
                              CLIPTokenizer, T5EncoderModel, T5TokenizerFast)
    common = {'local_files_only': True}
    text_encoder = CLIPTextModelWithProjection.from_pretrained(
        model_path, subfolder='text_encoder', variant='fp16', torch_dtype=torch.float16, **common).to('cuda')
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        model_path, subfolder='text_encoder_2', variant='fp16', torch_dtype=torch.float16, **common).to('cuda')
    text_encoder_3 = T5EncoderModel.from_pretrained(
        model_path, subfolder='text_encoder_3', torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True), **common)
    tokenizer = CLIPTokenizer.from_pretrained(model_path, subfolder='tokenizer', **common)
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_path, subfolder='tokenizer_2', **common)
    tokenizer_3 = T5TokenizerFast.from_pretrained(model_path, subfolder='tokenizer_3', **common)
    transformer = SD3Transformer2DModel.from_pretrained(
        model_path, subfolder='transformer', torch_dtype=torch.float16, **common).to('cuda')
    vae = AutoencoderKL.from_pretrained(model_path, subfolder='vae', torch_dtype=torch.float16, **common).to('cuda')
    kwargs = dict(text_encoder=text_encoder, text_encoder_2=text_encoder_2,
                  text_encoder_3=text_encoder_3, tokenizer=tokenizer,
                  tokenizer_2=tokenizer_2, tokenizer_3=tokenizer_3,
                  transformer=transformer, vae=vae, torch_dtype=torch.float16,
                  device_map='balanced', **common)
    inpaint = StableDiffusion3InpaintPipeline.from_pretrained(model_path, **kwargs)
    img2img = StableDiffusion3Img2ImgPipeline.from_pretrained(model_path, **kwargs)
    inpaint.set_progress_bar_config(disable=not process_bar)
    img2img.set_progress_bar_config(disable=not process_bar)
    return inpaint, img2img
