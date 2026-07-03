# -*- coding: utf-8 -*-
"""Step 02: Translate sunny / overcast UAV patches to the cloudy target domain.

This script loads the TCL-DiffTrans checkpoint trained by 01_train_tcl_difftrans.py
and performs route-aware image-to-image translation with:
    - text prompt guidance;
    - weather routing token r;
    - LVF condition token c_LVF;
    - LVF-guided region-aware latent preservation.

Outputs are the translated TC-images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from tcl_difftrans_model import (
    LVFConditionEncoder,
    RouteTokenEncoder,
    add_tcl_lora_to_unet,
    apply_region_aware_latent_preservation,
    build_encoder_hidden_states,
)
from tcl_difftrans_utils import (
    TCLDiffTransDataset,
    DOMAIN_ORDER,
    collate_records,
    image_to_latent_input,
    load_training_checkpoint,
    read_csv,
    rows_to_records,
    save_tensor_image,
    write_csv,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate source-domain UAV images into cloudy-domain TC-images.")
    parser.add_argument("--source_csv", required=True, help="translate_sources.csv from 00_prepare_tcl_difftrans_data.py")
    parser.add_argument("--pretrained_model_name_or_path", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--checkpoint", required=True, help="tcl_difftrans_final.pth produced by training")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--image_size", type=int, default=416)
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=6.5)
    parser.add_argument("--sunny_strength", type=float, default=0.35, help="Fallback strength for sunny -> cloudy translation")
    parser.add_argument("--overcast_strength", type=float, default=0.42, help="Fallback strength for overcast -> cloudy translation")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()



def tokenize_prompts(tokenizer, text_encoder, prompts, device) -> torch.Tensor:
    inputs = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    hidden_states = text_encoder(**inputs).last_hidden_state
    return hidden_states


@torch.no_grad()
def encode_latents(vae, image: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(image_to_latent_input(image)).latent_dist.sample()
    latents = latents * vae.config.scaling_factor
    return latents


@torch.no_grad()
def decode_latents(vae, latents: torch.Tensor) -> torch.Tensor:
    image = vae.decode(latents / vae.config.scaling_factor).sample
    image = (image / 2.0 + 0.5).clamp(0.0, 1.0)
    return image



def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        safety_checker=None,
    )
    vae = pipe.vae.to(device)
    text_encoder = pipe.text_encoder.to(device)
    tokenizer = pipe.tokenizer
    unet = pipe.unet.to(device)
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    hidden_dim = text_encoder.config.hidden_size
    route_encoder = RouteTokenEncoder(hidden_dim=hidden_dim).to(device)
    lvf_encoder = LVFConditionEncoder(hidden_dim=hidden_dim).to(device)

    add_tcl_lora_to_unet(unet, rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
    _ = load_training_checkpoint(args.checkpoint, unet, route_encoder, lvf_encoder, map_location=device)

    unet.eval()
    vae.eval()
    text_encoder.eval()
    route_encoder.eval()
    lvf_encoder.eval()

    rows = rows_to_records(read_csv(args.source_csv))
    dataset = TCLDiffTransDataset(args.source_csv, image_size=args.image_size)
    saved_rows = []

    for idx, row in enumerate(rows, 1):
        sample = dataset[idx - 1]
        image = sample["image"].unsqueeze(0).to(device)
        route_ids = torch.tensor([sample["route_id"]], dtype=torch.long, device=device)
        lvf_maps = {k: v.unsqueeze(0).to(device) for k, v in sample["lvf_maps"].items()}
        prompt = [sample["prompt"]]
        domain = sample["domain"]

        if domain == "sunny":
            strength = float(sample["strength"]) if float(sample["strength"]) > 0 else args.sunny_strength
            out_sub = out_dir / "sunny2cloudy"
        else:
            strength = float(sample["strength"]) if float(sample["strength"]) > 0 else args.overcast_strength
            out_sub = out_dir / "overcast2cloudy"
        out_sub.mkdir(parents=True, exist_ok=True)

        prompt_hidden = tokenize_prompts(tokenizer, text_encoder, prompt, device)
        null_hidden = tokenize_prompts(tokenizer, text_encoder, [""], device)
        route_token = route_encoder(route_ids)
        lvf_token, gate_latent, gate_full = lvf_encoder(lvf_maps)
        cond_hidden = build_encoder_hidden_states(prompt_hidden, route_token, lvf_token)
        uncond_hidden = build_encoder_hidden_states(null_hidden, route_token, lvf_token)

        scheduler.set_timesteps(args.num_inference_steps, device=device)
        timesteps = scheduler.timesteps

        init_latents = encode_latents(vae, image)
        init_step = min(int(args.num_inference_steps * strength), args.num_inference_steps)
        init_step = max(init_step, 1)
        t_start = max(args.num_inference_steps - init_step, 0)
        timesteps = timesteps[t_start:]

        noise = torch.randn_like(init_latents)
        latent_timestep = timesteps[0].view(1)
        latents = scheduler.add_noise(init_latents, noise, latent_timestep)

        for t in timesteps:
            latent_model_input = torch.cat([latents, latents], dim=0)
            hidden_input = torch.cat([uncond_hidden, cond_hidden], dim=0)
            noise_pred = unet(latent_model_input, t, encoder_hidden_states=hidden_input).sample
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + args.guidance_scale * (noise_pred_text - noise_pred_uncond)
            latents = scheduler.step(noise_pred, t, latents).prev_sample

            # Preserve the source structure in non-editable regions.
            source_noisy = scheduler.add_noise(init_latents, noise, t.view(1))
            latents = apply_region_aware_latent_preservation(latents, source_noisy, gate_latent)

        pred = decode_latents(vae, latents)
        final = gate_full * pred + (1.0 - gate_full) * image
        final = final.clamp(0.0, 1.0)

        out_path = out_sub / Path(row.image_rel).name
        save_tensor_image(final, out_path)
        saved_rows.append(
            {
                "image_rel": row.image_rel,
                "source_path": row.image_path,
                "output_path": str(out_path.resolve()),
                "domain": row.domain,
                "strength": strength,
                "prompt": row.prompt,
            }
        )

        if idx % 50 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] translated")

    write_csv(
        out_dir / "translation_outputs.csv",
        saved_rows,
        fieldnames=["image_rel", "source_path", "output_path", "domain", "strength", "prompt"],
    )
    print(f"Translation completed. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
