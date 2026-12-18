"""Calibrate PRICE and generate images or videos with it.

    python run.py calibrate --model flux --prompts PartiPrompts.tsv
    python run.py generate  --model flux --budget 9 --prompt "a red panda reading a book"
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video

from price import PRICE

MODELS = {
    "flux": {
        "repo": "black-forest-labs/FLUX.1-dev",
        "dtype": torch.bfloat16,
        "budgets": [9, 15, 21],
        "args": {"height": 1024, "width": 1024, "guidance_scale": 3.5},
    },
    "qwen": {
        "repo": "Qwen/Qwen-Image",
        "dtype": torch.bfloat16,
        "budgets": [7, 13],
        "args": {"height": 1024, "width": 1024, "true_cfg_scale": 4.0, "negative_prompt": " "},
    },
    "wan": {
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "dtype": {"default": torch.bfloat16, "vae": torch.float32},
        "budgets": [13, 21],
        "args": {"height": 480, "width": 832, "num_frames": 65, "guidance_scale": 5.0},
    },
}


def read_prompts(path):
    """Read PartiPrompts.tsv, or a text file with one prompt per line."""
    with open(path, encoding="utf-8", newline="") as f:
        if path.endswith(".tsv"):
            rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            return [row["Prompt"].strip() for row in rows]
        return [line.strip() for line in f if line.strip()]


def calibrate(args, pipe, sample):
    prompts = read_prompts(args.prompts)
    prompts = random.Random(args.seed).sample(prompts, args.num_prompts)

    def generate(k, prompt):
        sample(prompt, seed=args.seed + k, output_type="latent")

    table = PRICE(pipe).calibrate(generate, prompts, args.budgets or MODELS[args.model]["budgets"])
    table["prompts"] = prompts
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(json.dumps(table), encoding="utf-8")
    print(f"saved {args.table}")


def generate(args, pipe, sample):
    price = PRICE(pipe)
    if args.budget is not None:
        price.enable(args.budget, json.loads(args.table.read_text(encoding="utf-8")))

    start = time.perf_counter()
    output = sample(args.prompt, seed=args.seed)
    seconds = time.perf_counter() - start

    name = f"{args.model}_{'full' if args.budget is None else f'B{args.budget}'}_seed{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.model == "wan":
        path = args.output / f"{name}.mp4"
        export_to_video(output.frames[0], str(path), fps=16)
    else:
        path = args.output / f"{name}.png"
        output.images[0].save(path)

    full = [i for i, action in enumerate(price.actions) if action == "Full"]
    print(f"saved {path} in {seconds:.2f}s, {len(full)} full steps: {full}")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=MODELS, required=True)
    common.add_argument("--model-path", help="local weights; defaults to the Hugging Face repo")
    common.add_argument("--table", type=Path, help="defaults to calibration/<model>.json")
    common.add_argument("--steps", type=int, default=50)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--device", default="cuda")

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    cal = commands.add_parser("calibrate", parents=[common])
    cal.add_argument("--prompts", required=True, help="PartiPrompts.tsv or one prompt per line")
    cal.add_argument("--num-prompts", type=int, default=32)
    cal.add_argument("--budgets", type=int, nargs="+", help="defaults to the budgets in the paper")

    gen = commands.add_parser("generate", parents=[common])
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--budget", type=int, help="full evaluations B; omit to disable caching")
    gen.add_argument("--output", type=Path, default=Path("outputs"))

    args = parser.parse_args()
    args.table = args.table or Path("calibration") / f"{args.model}.json"

    spec = MODELS[args.model]
    pipe = DiffusionPipeline.from_pretrained(args.model_path or spec["repo"], torch_dtype=spec["dtype"])
    pipe.to(args.device)

    def sample(prompt, seed, **kwargs):
        generator = torch.Generator("cpu").manual_seed(seed)
        return pipe(prompt, num_inference_steps=args.steps, generator=generator, **spec["args"], **kwargs)

    (calibrate if args.command == "calibrate" else generate)(args, pipe, sample)


if __name__ == "__main__":
    main()
