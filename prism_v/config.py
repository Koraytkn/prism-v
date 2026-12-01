"""Single run config -> per-step settings. Fixed settings of the paper (model revisions, sampling grid,
decoding, generation) live here; the user-facing options are in configs/default.yaml."""
import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

SUBJECT_MODELS = {
    "resnet18": {"name": "resnet18", "weights": "IMAGENET1K_V1"},
    "vit_b_16": {"name": "vit_b_16", "weights": "IMAGENET1K_V1"},
    "resnet50_places365": {"name": "resnet50", "checkpoint": {
        "url": "http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar",
        "sha256": "46529c86902bd0cfb0ea562a30b2850c28d2620d96282b3db9c318e1d774f6c5",
        "num_classes": 365, "strip_prefix": "module."}},
}

# probing data: ImageNet-21k (Winter 2021, 13,151,276 images), streamed once in a seeded shuffled order
PROBING_STREAM = {
    "hf_repo": "timm/imagenet-w21-webp-wds", "hf_revision": "27e886b015251f2cbe809833445c307321b748ac",
    "hf_split": "train", "image_column": "webp", "shuffle_buffer": 10_000, "seed": 42,
    "batch_size": 64, "num_workers": 8,
}

# control set: full validation split of the subject model's training data
CONTROL_SETS = {
    "imagenet1k_val": {"name": "imagenet1k_val", "hf_repo": "ILSVRC/imagenet-1k",
                       "hf_revision": "49e2ee26f3810fb5a7536bbf732a7b07389a47b5", "hf_split": "validation",
                       "n_control": 50_000},
    "places365_val": {"name": "places365_val", "hf_repo": "dpdl-benchmark/Places365-Validation",
                      "hf_revision": "f11b9b3c7ddd678ba92fd6862296b0d42c8723bb", "hf_split": "train",
                      "n_control": 36_500},
}
CONTROL_FOR_MODEL = {"resnet18": "imagenet1k_val", "vit_b_16": "imagenet1k_val",
                     "resnet50_places365": "places365_val"}

IMAGE_ENCODERS = {
    "dinov2_large": {"name": "dinov2_large", "hf_repo": "facebook/dinov2-large",
                     "hf_revision": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c", "output_dim": 1024},
    "dinov3_vitl": {"name": "dinov3_vitl", "hf_repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
                    "hf_revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51", "output_dim": 1024},
    "openclip_vitl14": {"name": "openclip_vitl14", "hf_repo": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
                        "hf_revision": "1627032197142fbe2a7cfec626f4ced3ae60d07a", "output_dim": 768},
}

VLM = {"hf_repo": "Qwen/Qwen3.5-9B", "hf_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}

_SYSTEM = "You are an expert visual concept analyst."
_INTRO = ("You are shown {n} images that were grouped together by an automatic system because they share "
          "a common visual concept or pattern.\n\n")
PROMPTS = {
    "descriptive": {
        "system": _SYSTEM, "max_new_tokens": 160, "max_words": 30,
        "user_template": _INTRO + (
            "Identify the most specific concept that is present in as many of these images as possible, and "
            "describe ONE prototypical example of it concretely — name colors, materials, textures, shapes, or "
            "characteristic poses that are visibly shared. If no single concept covers every image, choose the one "
            "shown in the greatest number of images rather than describing any single image. Frame the description "
            "around a single subject in the singular form (for example \"a dark-glass wine bottle with a printed "
            "label\" rather than \"bottles of wine with labels\"), so that a reader or a text-to-image model would "
            "picture one canonical instance rather than a group or grid. Also state how the subject is framed if the "
            "images agree on it — for example a tightly cropped close-up filling the frame, a full object seen at a "
            "distance, or a subject within a wider scene — so the described viewpoint matches the images. Avoid "
            "generic filler that adds words without detail (for example \"unified by their X form\", \"with varied "
            "X\", or \"in various settings\"). Respond with one noun phrase of roughly 10 to 25 words. Do not give "
            "multiple alternatives, explanations, or trailing punctuation.\n\nConcept:\n"),
    },
    "concise": {
        "system": _SYSTEM, "max_new_tokens": 32, "max_words": 5,
        "user_template": _INTRO + (
            "Identify the single most specific concept that unites ALL of these images. Respond with a concise noun "
            "phrase of AT MOST 5 words. Do not include explanations, alternative answers, or trailing punctuation."
            "\n\nConcept:\n"),
    },
}

GENERATORS = {
    "sd35_large": {"name": "sd35_large", "hf_repo": "stabilityai/stable-diffusion-3.5-large",
                   "hf_revision": "ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f", "steps": 28, "guidance_scale": 4.5,
                   "dtype": "bfloat16", "batch_size": 2},
    "sdxl_base": {"name": "sdxl_base", "hf_repo": "stabilityai/stable-diffusion-xl-base-1.0",
                  "hf_revision": "462165984030d82259a11f4367a4eed129e94a7b", "steps": 50, "guidance_scale": 5.0,
                  "dtype": "float16", "batch_size": 4},
}

TEXT_ENCODER = {"hf_repo": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
                "hf_revision": "1627032197142fbe2a7cfec626f4ced3ae60d07a"}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """User config layered over configs/default.yaml."""
    default = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    return _merge(default, yaml.safe_load(Path(path).read_text()))


def step_configs(cfg: dict) -> dict:
    model = cfg["model"]
    stream = dict(PROBING_STREAM)
    if cfg["sampling"].get("max_images"):
        stream["take_n"] = int(cfg["sampling"]["max_images"])

    if cfg["sampling"]["method"] == "top_k":
        sampling = {"method": "top_k", "top_k": int(cfg["sampling"].get("top_k", 100))}
    else:
        # 101 levels from the 99.9th percentile to the maximum (the first one tracks the running minimum)
        sampling = {"method": "percentile", "percentile_step": 0.00001, "start": 0.999, "end": 1.0}

    control = dict(CONTROL_SETS[CONTROL_FOR_MODEL[model]])
    if cfg["scoring"].get("control_images"):
        control.update(n_control=int(cfg["scoring"]["control_images"]), balanced=True)

    step1 = {
        "model": SUBJECT_MODELS[model],
        "layer": cfg["layer"],
        "aggregation": cfg["aggregation"],
        # ViT: global pooling runs over the 196 patch tokens, without the CLS token
        "exclude_cls_token": model == "vit_b_16" and cfg["aggregation"] != "cls",
        "neurons": cfg.get("neurons"),
        "n_random": cfg.get("n_random"),
        "sampling": sampling,
        "stream": stream,
        "seed": cfg["seed"],
    }
    return {
        "1": step1,
        "2": {"encoder": IMAGE_ENCODERS[cfg["clustering"]["encoder"]], "k": int(cfg["clustering"]["k"]),
              "centering_images": int(cfg["clustering"]["centering_images"]),
              "centering_cache": str(Path(cfg["output_root"]) / "centering"), "stream": PROBING_STREAM,
              "seed": cfg["seed"]},
        "3": {"vlm": VLM, "prompt": PROMPTS[cfg["labeling"]["prompt"]],
              "images_per_cluster": int(cfg["labeling"]["images_per_cluster"])},
        "4": {"generator": GENERATORS[cfg["scoring"]["generator"]],
              "images_per_description": int(cfg["scoring"]["images_per_description"]),
              "control": control, "seed": cfg["seed"], "save_images": bool(cfg["scoring"].get("save_images", True))},
        "5": {"text_encoder": TEXT_ENCODER},
    }
