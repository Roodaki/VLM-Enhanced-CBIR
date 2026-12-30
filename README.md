# VLM-Enhanced Content-Based Image Retrieval

Does adding text written by a vision-language model (VLM) to CLIP image embeddings improve image-to-image retrieval? This repository captions every image, optionally fine-tunes CLIP with LoRA, fuses image and caption embeddings, and measures retrieval on held-out queries.

## Repository structure

```
vlm_cbir/
  captioning.py     caption images with a VLM (Groq API)
  data.py           captions, image cache, train/val/test splits
  model.py          CLIP with LoRA, embedding extraction
  siglip.py         SigLIP 2 with LoRA, the main multimodal model
  convnext.py       ConvNeXt with CLIP's text encoder, the photo-only rival
  losses.py         InfoNCE, UniCL, label proxies
  train.py          train, evaluate and save one or more runs
  evaluate.py       protocols; fusion weights chosen on validation
  report.py         tables and paired confidence intervals
  metrics.py        fusion and exact cosine retrieval metrics
  plots/            retrieval curves, loss curves, t-SNE
configs/            captioning settings
prompts/            captioning prompt
splits/             fixed 70/10/20 splits
tests/              unit tests and a regression test
output/captions/    released captions
output/results/     v1_full_dataset (first draft), v2_clean_split (current)
```

## Installation

```bash
git clone https://github.com/Roodaki/VLM-Enhanced-CBIR.git
cd VLM-Enhanced-CBIR
pip install -r requirements.txt
cp .env.example .env    # then set CBIR_DATA_ROOT (and GROQ_API_KEYS for captioning)
```

## Usage

```bash
python -m vlm_cbir.data Corel-10K GHIM-10K        # image cache (1.5 GB each) and splits
python -m vlm_cbir.train --dataset Corel-10K --objective zeroshot
python -m vlm_cbir.train --dataset Corel-10K GHIM-10K --objective infonce unicl --seed 0 1 2
python -m vlm_cbir.report > output/results/v2_clean_split/SUMMARY.md
bash experiments.sh                               # every run; stop and restart at any time (Windows: start_training.cmd)
python -m pytest tests -q
python -m vlm_cbir.captioning                     # only to caption a new dataset
```

Finished runs are skipped, so an interrupted command can be repeated. Training fits in 4 GB of GPU memory.

| Objective | Captions | Class labels |
|---|---|---|
| `zeroshot` | no training | no training |
| `infonce` | yes | no |
| `unicl` | yes | yes |
| `proxy` | no text | yes |
| `classid` | replaced by "class 17" | yes |
| `shuffled` | permuted within each class | yes |

`--caption primary` or `--caption extended` uses one caption field instead of both.
Other settings are changed with `--set`, for example `--tag full --set tune=full lr=1e-5`.

## Evaluation protocol

- Each class is split 70/10/20 into train, validation and test. Identical images stay on the same side.
- Queries are test images. The query itself is never returned.
- `full`: the gallery is every other image. `test`: the gallery is the other test images only.
- The training epoch and the fusion weight are chosen on validation images only.
- An image is relevant if it has the same class label. We report mAP over the full ranking, and mAP, precision and recall at K.

The first draft (`v1_full_dataset`) used all images as queries, including the 90% used for training. Those numbers are kept for reference and should not be read as held-out performance.

## Datasets

| Dataset | Images | Classes | Source |
|---|---|---|---|
| Corel-10K | 10,000 | 100 | [Kaggle](https://www.kaggle.com/datasets/amirhosseinroodaki/corel-1k-corel-5k-and-corel-10k-datasets) |
| GHIM-10K | 10,000 | 20 | [Kaggle](https://www.kaggle.com/datasets/guohey/ghim10k) |

Both datasets are used for training and evaluation, each on its own split.

### Multimodal Datasets (MM-*)

As part of this research, enriched versions of both datasets have been released — each image is paired with its VLM-generated semantic caption in the format consumed by this pipeline.

| Dataset | Based on | Kaggle |
|---------|----------|--------|
| **MM-GHIM-10K** | GHIM-10K + Llama 4 Scout captions | [↗ Download](https://www.kaggle.com/datasets/amirhosseinroodaki/mm-ghim-10k) |
| **MM-Corel-10K** | Corel-10K + Llama 4 Scout captions | [↗ Download](https://www.kaggle.com/datasets/amirhosseinroodaki/mm-corel-10k) |

The same captions are in `output/captions/`, so caption generation can be skipped. Seven entries (five Corel-10K, two GHIM-10K) that held unparsed JSON are repaired in this repository.

### Pre-Extracted Features (first draft)

These come from the first (v1) experiments, trained on 90% of the images they contain. Pre-computed `.npz` feature files are available for direct download. Each file contains all 13 arrays listed below.

| Dataset | Host | Download |
|---------|------|----------|
| **Corel-10K** features | MEGA | [↗ Download](https://mega.nz/file/dx53xSDS#f93DJY0JRPCXHHvW1XJYBBLYxHwxV9DJnb5fWW0xpzg) |
| **GHIM-10K** features | MEGA | [↗ Download](https://mega.nz/file/11plWYSI#ZS97_bZwicOwsapNxKcINIDcSscJjU_ztqpOuDFa0Pc) |

#### `.npz` File Structure

Each feature file contains the following arrays:

```
clip_multimodal_features.npz
│
├── image_features          float32  (N, 512)   L2-normalised image embeddings
├── text_features           float32  (N, 512)   L2-normalised caption embeddings
├── paths                   str      (N,)        Relative image paths (used as IDs)
├── fusion_meta             str      scalar      JSON string — fusion config per variant
│
├── fused_concat            float32  (N, 1024)  Concatenation of image + text
├── fused_avg               float32  (N, 512)   Element-wise average, re-normalised
├── fused_weighted_01       float32  (N, 512)   img×0.9 + txt×0.1, re-normalised
├── fused_weighted_02       float32  (N, 512)   img×0.8 + txt×0.2, re-normalised
├── fused_weighted_03       float32  (N, 512)   img×0.7 + txt×0.3, re-normalised
├── fused_weighted_04       float32  (N, 512)   img×0.6 + txt×0.4, re-normalised
├── fused_weighted_05       float32  (N, 512)   img×0.5 + txt×0.5, re-normalised
├── fused_weighted_06       float32  (N, 512)   img×0.4 + txt×0.6, re-normalised
├── fused_weighted_07       float32  (N, 512)   img×0.3 + txt×0.7, re-normalised
├── fused_weighted_08       float32  (N, 512)   img×0.2 + txt×0.8, re-normalised
└── fused_weighted_09       float32  (N, 512)   img×0.1 + txt×0.9, re-normalised
```

Load and inspect with:

```python
import numpy as np, json

data = np.load("clip_multimodal_features.npz", allow_pickle=True)
print(list(data.keys()))                          # all available arrays
print(data["image_features"].shape)               # (N, 512)
fusion_meta = json.loads(data["fusion_meta"].item())
print(fusion_meta["fused_weighted_03"])
# {'fusion_mode': 'weighted', 'text_weight': 0.3, 'dim': 512}
```

## License

See [LICENSE](LICENSE).
