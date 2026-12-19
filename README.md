# Can You Hear the Biome? — Code

Code for the blog post
[Can You Hear the Biome? Game Music-to-Scene Classification](https://planet4869.github.io/blog/can-you-hear-the-biome/).

> **⚠️ Work in progress: this is an earlier version of the code.**
> The notebooks uploaded here are a previous, simpler version of the pipeline
> (8 classes, averaged-layer embeddings, random split). They are **not** the exact
> code used for the results in the blog post (6 classes, layer sweep, track-disjoint split).
> I plan to replace them with the final version. See
> [Scope and differences from the blog post](#scope-and-differences-from-the-blog-post).

The idea: given a game soundtrack, can a classifier built on top of frozen
[MERT](https://huggingface.co/m-a-p/MERT-v1-95M) audio embeddings tell which
environment (biome) the track was written for?

```
audio (mp3) -> MERT (frozen) -> track embedding -> small MLP head -> biome
```

## Files

| File | What it does |
| --- | --- |
| `mert_embedding_extractor.ipynb` | Reads a manifest CSV, embeds every track with MERT, and saves the embeddings to a `.npz` cache. Re-running only embeds tracks that are not cached yet. |
| `GameOST_Classifier_v3.ipynb` | Loads the cached embeddings, trains an MLP classifier, evaluates it (classification report, confusion matrix, loss curve), and includes an optional cell that predicts new mp3 files directly. |

## Data (not included)

The audio is **not included** in this repository. The tracks are copyrighted
game soundtracks, and the full dataset is too large to host. To run the code,
prepare your own audio files and a manifest CSV with two columns:

```
filepath,label
/path/to/track_001.mp3,forest
/path/to/track_002.mp3,desert
...
```

`filepath` is used as the cache key, so it must stay identical between the
extraction step and the training step.

## Setup

Both notebooks were written for Google Colab (GPU recommended for extraction).

```bash
pip install torch torchaudio transformers librosa numpy pandas scikit-learn matplotlib tqdm
```

The notebooks contain hard-coded Google Drive paths such as
`/content/drive/MyDrive/maple_dataset/...`. Edit these to point to your own files.

## How it works

### 1. Embedding extraction (`mert_embedding_extractor.ipynb`)

- Model: `m-a-p/MERT-v1-95M` (Hugging Face), frozen.
- Each track is resampled to the model's sampling rate and cut into 15-second
  segments (`SEGMENT_SEC = 15`); a trailing piece shorter than one second is skipped.
- For each segment, the hidden states of all layers are averaged over time and
  then over layers, giving one 768-d vector. The segment vectors are averaged
  into one vector per track.
- Results are saved to `mert_embeddings_for_classifier.npz` as
  `{filepath: embedding}`. The cache is written after every track, so an
  interrupted run can resume.

### 2. Classifier (`GameOST_Classifier_v3.ipynb`)

- Input: an `.npz` file with arrays `embeddings`, `labels` (integer ids) and `classes` (class names).
- Split: 8:1:1 stratified train / validation / test (`random_state = 42`).
- Model: `Linear(768 -> 256) -> SiLU -> Dropout(0.3) -> Linear(256 -> n_classes)`.
- Training: Adam (lr 1e-4), batch size 16, up to 300 epochs, class-weighted
  cross-entropy, `ReduceLROnPlateau` (factor 0.5, patience 3), early stopping on
  validation loss (patience 8). The best checkpoint is saved as `region_classifier.pt`.
- Outputs: `label_encoder_classes.npy`, `loss_curve.png`, a confusion matrix PNG, and a per-class report.
- Optional last cell: embeds every mp3 in a folder on the fly and predicts it by
  averaging the per-segment probabilities.

## Usage

1. Run `mert_embedding_extractor.ipynb` with `MANIFEST_PATH` pointing to your manifest.
2. Convert the cache into the array format the classifier expects (see the note below).
3. Run `GameOST_Classifier_v3.ipynb` from top to bottom. Training only needs to run once;
   the later cells can be reused for evaluation or prediction.

**Note on the cache format.** The extractor saves a dict keyed by file path,
while the classifier loads arrays named `embeddings`, `labels` and `classes`.
A small conversion step in between is needed. A sketch:

```python
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder

cache = np.load("mert_embeddings_for_classifier.npz", allow_pickle=True)
manifest = pd.read_csv("manifest.csv")
manifest = manifest[manifest["filepath"].isin(cache.files)]

le = LabelEncoder().fit(manifest["label"])
np.savez(
    "classifier_input.npz",
    embeddings=np.stack([cache[p] for p in manifest["filepath"]]),
    labels=le.transform(manifest["label"]),
    classes=le.classes_,
)
```

Then set `EMBEDDING_CACHE_PATH` in the classifier notebook to `classifier_input.npz`.

## Scope and differences from the blog post

The notebooks in this repository are an **earlier, simpler version** of the
pipeline and are not the exact code behind the numbers in the blog post.

| | This code | Blog post |
| --- | --- | --- |
| Classes | 8 (cave, city_machine, desert_rock, forest_jungle, hell, sea_underwater, snow_ice, space) | 6 (forest, desert, snow_ice, jungle, cave_underground, ocean_water) |
| Embedding | MERT-v1-95M, all layers averaged, 768-d | single best layer chosen by a layer sweep, 1024-d |
| Head | 768 -> 256 -> n_classes | 1024 -> 64 -> 6 |
| Evaluation | random stratified 8:1:1 split on track embeddings | track-disjoint split (GroupKFold), modern-era tier only, matched 50-track human comparison |

For reference, the last recorded run of the classifier notebook (8 classes,
128 test tracks) reached about 0.80 accuracy and 0.80 macro-F1. These numbers are
**not comparable** to the blog's results because the label set, data and
evaluation protocol differ.

## License

Code only. Audio files and game assets belong to their respective owners.
