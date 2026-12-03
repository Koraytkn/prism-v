# PRISM-V: Multi-Concept Feature Descriptions for Vision Models

Code for the paper **Polysemanticity Persists Across Layers: Multi-Concept Feature Descriptions for Vision Models**
([arXiv:2612.02560](https://arxiv.org/abs/2612.02560)).

<p align="center">
  <img width="900" src="assets/teaser.png">
</p>

Methods for describing neurons of vision models usually assign one description per neuron, although many
neurons respond to several unrelated concepts. PRISM-V describes each neuron by several scored concepts. It
samples images from the top percentiles of the neuron's activation distribution, clusters them in the
embedding space of a self-supervised image encoder, and describes each cluster with a vision-language model.
Each description is scored by how strongly images synthesized from it activate the neuron relative to natural
images. The descriptions of a neuron also give its polysemanticity: their dissimilarity, and the number of
distinct concepts that the scores support.

## Repository overview

```
run.py                 end-to-end pipeline (one config)
configs/               default.yaml (paper defaults) and configs for the other subject models
prism_v/               pipeline code; prism_v/steps/ holds the five steps
results/               our results for the ten layers evaluated in the paper (CSV)
scripts/               cross-layer analysis: co-activation and joint sampling
```

## Installation

Python 3.11 and a CUDA GPU are required. The paper's runs used one NVIDIA A100 (80 GB).

```bash
pip install -r requirements.txt
```

Models and data are loaded from the Hugging Face Hub at fixed revisions. Accept the terms of these gated
repositories and log in (`huggingface-cli login` or `export HF_TOKEN=...`):

- [timm/imagenet-w21-webp-wds](https://huggingface.co/datasets/timm/imagenet-w21-webp-wds) (ImageNet-21k, probing data)
- [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) (validation split, control images)
- [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) (image synthesis)

The Places365 ResNet50 checkpoint is downloaded from the [Places365 release](http://places2.csail.mit.edu/) and verified by its sha256.

## Running PRISM-V

```bash
python run.py --config configs/default.yaml        # ResNet18 layer4, 50 neurons, paper settings
python run.py --config configs/vit_b_16_cls.yaml   # other subject models: see configs/
python run.py --config configs/default.yaml --steps 3-5   # rerun later steps on existing outputs
```

The pipeline runs five steps:

| Step | | Output |
|---|---|---|
| 1 | Percentile sampling: one pass over ImageNet-21k, 100 percentile levels of the top 0.1% per neuron | exemplar images |
| 2 | Concept clustering: DINOv2 ViT-L/14 embeddings, centered, k-means with k = 5 | clusters |
| 3 | Concept labeling: Qwen3.5-9B describes the 8 images closest to each cluster centroid | descriptions |
| 4 | Description scoring: 30 images per description from Stable Diffusion 3.5 Large, AUROC and MAD against the full validation split | scores |
| 5 | Polysemanticity: description similarities (OpenCLIP ViT-L/14 text encoder), concept counts, CSV export | results |

Wall-clock time per layer of 50 neurons on one A100: sampling 12.5–21 h, scoring about 30 h, all other steps minutes.

### Configuration

A config only needs the keys that differ from [`configs/default.yaml`](configs/default.yaml). The design
choices compared in the paper are options there:

| Key | Default | Alternatives |
|---|---|---|
| `aggregation` | `gap` | `gmp`; `cls` (CLS token, ViT `encoder.ln`) |
| `sampling.method` | `percentile` | `top_k` (the 100 most activating images) |
| `clustering.encoder` | `dinov2_large` | `openclip_vitl14`, `dinov3_vitl` |
| `labeling.prompt` | `descriptive` | `concise` |
| `scoring.generator` | `sd35_large` | `sdxl_base` |
| `neurons` | 50 ids | `n_random: <n>` for a seeded random draw |

### Outputs

Intermediate outputs of each step are written to `outputs/<run_name>/`. The results go to `results/<run_name>/`:

- `descriptions.csv`: one row per description: `description`, `auroc`, `mad`, `concept_group` (merged
  near-duplicate descriptions share a group) and `supported` (AUROC > 0.5).
- `neurons.csv`: one row per neuron: the best description (highest AUROC) with its AUROC and MAD, the mean
  AUROC and MAD over all descriptions, `polysemanticity_score` (one minus the mean pairwise cosine
  similarity of the descriptions), `concepts` (κ) and `verified_concepts` (κ⁺, supported descriptions only).
- `summary.csv`: mean with 95% bootstrap confidence interval and median of each column over the neurons.
- `config.yaml`: the full config of the run.

## Results

[`results/`](results/) contains the results of the paper for 50 neurons in each layer. Each folder holds the
`config.yaml` that regenerates it.

| Subject model | Layers |
|---|---|
| ResNet18 (ImageNet-1k) | `resnet18_layer1` … `resnet18_layer4` |
| ResNet50 (Places365) | `resnet50_places365_layer4` |
| ViT-B/16 (ImageNet-1k) | `vit_b_16_cls`; MLP neurons `vit_b_16_block3`, `_block6`, `_block9`, `_block11` |

## Cross-layer analysis

Two scripts analyze how neurons of an earlier layer relate to the concepts of an anchor neuron (Sec. 5 of the
paper). Both start from a finished run.

```bash
# rank layer3 neurons by AUROC x MAD on the exemplars of each concept of layer4 neuron 182
python scripts/coactivation.py --run outputs/resnet18_layer4 --anchor 182 --target-layer layer3

# sample, cluster and describe images that activate both neurons of a pair
python scripts/joint_sampling.py --config configs/default.yaml --pairs layer3:65,layer4:182
```

`coactivation.py` writes the top-25 upstream neurons per concept and their overlaps. A good partner for
joint sampling ranks high for one concept and low for the others.

## License

The code and results in this repository are released under the [MIT License](LICENSE). Models and datasets
downloaded by the pipeline are subject to their own licenses and terms of use.

## Citation

```bibtex
@misc{tekin2026prismv,
  title         = {Polysemanticity Persists Across Layers: Multi-Concept Feature Descriptions for Vision Models},
  author        = {Tekin, Koray and Eberle, Oliver and Kopf, Laura},
  year          = {2026},
  eprint        = {2612.02560},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.02560}
}
```

PRISM-V builds on [PRISM](https://github.com/lkopf/prism) and evaluates descriptions with
[CoSy](https://github.com/lkopf/cosy).
