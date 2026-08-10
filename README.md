# Chess Endgame Concept-Level Assessment Framework

> A CNN-based framework that repurposes a Syzygy tablebase classifier as a personalised chess endgame tutor — discovering structural concepts automatically and adapting puzzle selection to individual weaknesses.

---

## Overview

Modern chess engines evaluate positions with mathematical precision but offer no explanation of *why* a position is winning or losing. This project bridges that gap by training a convolutional neural network (CNN) on Syzygy tablebase ground truth and then repurposing its intermediate activations as geometric fingerprints of board structure.

Rather than using the final classification output, the framework extracts **512-dimensional conv1 activation vectors** for every position. These embeddings are clustered by cosine similarity to discover abstract endgame concepts — such as king opposition, rook-file control, and pawn-promotion races — without any manually defined taxonomy. A player profiling system tracks per-concept accuracy and response latency, enabling an adaptive puzzle sampler to target structural weaknesses at ~40 ms retrieval latency.

The accompanying paper reports 185 stable concept clusters with 92% expert label agreement and 91% top-3 retrieval accuracy on a held-out Lichess test split.

---

## Key Features

- **5-class WDL classification** — Win, Cursed Win, Draw, Blessed Loss, Loss, derived from Syzygy DTZ labels
- **Conv1 neural fingerprints** — 512-dimensional embeddings that capture local board geometry before spatial pooling compresses the signal
- **Cosine similarity retrieval** — find structurally related positions across a 52,000-position database in ~40 ms
- **t-SNE visualisation** — 2D and 3D projections of the full embedding space, with clustering performed in the original high-dimensional space first (methodologically preferred)
- **Activation heatmaps** — per-filter conv1 overlays and FC1 neuron grids that make the model's spatial focus visible
- **Signed difference maps** — highlight how retrieved neighbours diverge from the query at the FC1 level, exposing sub-variant structure within a concept cluster
- **Board rendering** — FEN strings rendered as high-resolution PNG boards via `cairosvg`, with optional blue/white query highlighting

---

## Architecture

```
Input: 12×8×8 board tensor (one channel per piece type × colour)
  │
  ├─ Conv1  64 filters, 3×3, padding=1 → ReLU → [64×8×8]
  │          └─ ★ Neural fingerprint extracted here (flattened to 512-dim)
  │
  ├─ MaxPool → Conv2  128 filters, 3×3 → ReLU → MaxPool → [128×4×4]
  │
  ├─ Conv3  256 filters, 3×3 → ReLU → MaxPool → MaxPool → [256×1×1]
  │
  ├─ FC1   256 → 512 → ReLU
  │
  └─ FC2   512 → 5 logits  (Loss / Blessed Loss / Draw / Cursed Win / Win)
```

Board encoding uses a sparse one-hot 12-channel tensor: channels 0–5 encode white pieces (pawn through king), channels 6–11 encode their black counterparts. Castling rights and en passant are deliberately omitted as they are irrelevant to late endgame structure.

---

## Repository Structure

```
.
├── Capstone2026.ipynb          # Main notebook — all code lives here
├── endgame_cnn50EPOCHS.pth     # Pre-trained model weights (see note below)
├── dblist.txt                  # Curated list of endgame FEN strings
├── syzygy_345/                 # Syzygy 3-4-5 piece tablebases (downloaded separately)
└── README.md
```

> **Model weights** — `endgame_cnn50EPOCHS.pth` is the checkpoint produced by training the CNN for 50 epochs on balanced Syzygy tablebase batches. If the file is not included in this repository, re-train using the notebook's training cells or contact the authors.

---

## Requirements

```bash
pip install torch numpy python-chess scikit-learn matplotlib tqdm cairosvg pillow
```

| Package | Purpose |
|---|---|
| `torch` | CNN model, tensor operations |
| `python-chess` | FEN parsing, board rendering, Syzygy probing |
| `scikit-learn` | KMeans clustering, t-SNE projection |
| `matplotlib` | All visualisations |
| `cairosvg` | High-quality PNG board rendering from SVG |
| `pillow` | Image handling |
| `tqdm` | Progress bars during database construction |

---

## Quick Start

### 1. Download Syzygy Tablebases (optional — needed for training/probing only)

```bash
curl -s http://tablebase.sesse.net/syzygy/3-4-5/ \
  | grep -oE 'href="[^"]+\.rtbw"' \
  | sed 's/href="//;s/"//' \
  | sed 's|^|http://tablebase.sesse.net/syzygy/3-4-5/|' \
  | wget -i - -P syzygy_345 -c --wait=1 --limit-rate=1m
```

### 2. Load the Model

```python
PATH_TO_MODEL = 'endgame_cnn50EPOCHS.pth'
model, device = load_model(PATH_TO_MODEL)
```

### 3. Run Inference on a Position

```python
SAMPLE_FEN = "8/8/8/8/8/2k5/2r5/K7 w - - 0 1"
result = predict_with_activations(model, device, SAMPLE_FEN)
print(result["label"])          # e.g. "Loss (-2)"
print(result["activations"].keys())   # dict_keys(['conv1', 'conv2', 'conv3', 'fc1'])
```

### 4. Visualise Activations

```python
# All layers at once (conv layers → filter grids, FC layers → bar/heatmap)
visualize_activations(result["activations"])

# Or show the board
show_fen(SAMPLE_FEN)
```

### 5. Build the Position Database

```python
database = []
fen_list = dblist.strip().split("\n")   # dblist is the FEN corpus defined in the notebook

for fen in fen_list:
    result = predict_with_activations(model, device, fen)
    vec = extract_feature_vector(result["activations"])
    database.append({"fen": fen, "vector": vec})
```

`extract_feature_vector` concatenates the flattened conv3 output (256-dim) with the FC1 activations (512-dim) into a normalised 768-dimensional vector used for cosine similarity retrieval.

### 6. Retrieve Similar Positions

```python
similar = get_similar_positions(model, device, SAMPLE_FEN, database, top_k=5)
for sim_score, fen in similar:
    print(f"{sim_score:.4f}  {fen}")
```

### 7. Visualise Activation Comparisons

```python
# Collect activations for query + retrieved neighbours
activations_list = []
positions_to_show = [SAMPLE_FEN] + [fen for _, fen in similar]
for fen in positions_to_show:
    acts = predict_with_activations(model, device, fen)
    activations_list.append(acts["activations"])

# Conv1: spatial heatmaps (query highlighted in blue)
visualize_positions_and_activations(activations_list, fen_labels=positions_to_show, layer_name="conv1")

# FC1: top-k neuron bar charts + reshaped grid + signed difference maps
visualize_positions_and_activations(activations_list, fen_labels=positions_to_show, layer_name="fc1")
```

### 8. Cluster and Visualise the Embedding Space

The notebook implements two clustering approaches. The paper recommends **cluster first, then project**:

```python
# Step 1: Extract all vectors
vectors_array = np.array([item["vector"].cpu().numpy() for item in database])

# Step 2: Cluster in high-dimensional space (preferred — avoids t-SNE artefacts)
kmeans = KMeans(n_clusters=7, random_state=42, n_init='auto')
cluster_labels = kmeans.fit_predict(vectors_array)

# Step 3: Project to 3D for visualisation only
tsne_3d = TSNE(n_components=3, perplexity=30, random_state=42)
reduced = tsne_3d.fit_transform(vectors_array)
```

The notebook also includes a compound figure that pairs each cluster's 3D distribution with three representative board positions sampled nearest the cluster centroid.

---

## Self-Curated Dataset

The repository includes `self_curated_dataset.csv` — the retrieval database used in all experiments (11,450 endgame positions with ≤7 pieces). It was assembled from two sources:

| Source | Positions | WDL Labels | Piece Range |
|--------|-----------|------------|-------------|
| Syzygy 3–5 piece tablebases | 1,450 | Ground-truth (chess.syzygy probe) | 3–5 |
| Lichess open puzzle database | 10,000 | N/A | 3–7 |

### Dataset Columns

| Column | Description |
|--------|-------------|
| `fen` | Forsyth-Edwards Notation string |
| `wdl_label` | Win (+2) / Draw (0) / Loss (−2) / N/A |
| `source` | Data origin (Syzygy or Lichess) |
| `piece_count` | Number of pieces on the board |
| `side_to_move` | `white` or `black` |

### Reproducing the Dataset

```bash
pip install python-chess zstandard
python build_self_curated_dataset.py
```

This script samples positions from `syzygy_345/` and streams the Lichess puzzle database, applying the same filters described in the paper (endgame theme tag, ≤7 piece constraint). The Lichess CSV is downloaded automatically on first run (~290 MB).

### DOI / Access

The dataset is available at: **[10.6084/m9.figshare.33197226](https://doi.org/10.6084/m9.figshare.33197226)**

## Visualisation Reference

| Function | Layer | What it shows |
|---|---|---|
| `visualize_activations` | all | Quick overview: filter grids for conv layers, line plots for FC layers |
| `visualize_positions_and_activations(..., layer_name="conv1")` | conv1 | Spatial heatmaps per filter; combined heatmap reveals shared focal zone |
| `visualize_positions_and_activations(..., layer_name="fc1")` | FC1 | Row 0: boards · Row 1: top-k neuron bar chart · Row 2: reshaped neuron grid · Row 3: signed difference vs query |
| `fen_to_image(fen, highlight=True)` | — | Board rendered as PIL Image; blue/white theme marks the query position |
| t-SNE scatter (notebook) | — | 2D or 3D projection coloured by cluster membership |
| Cluster grid (notebook) | — | Per-cluster 3D inset + 3 nearest-centroid board positions |

---

## How the Concept Discovery Works

1. Every FEN is passed through the model with a forward hook attached to `conv1`.
2. The 64×8×8 activation tensor is flattened to a 512-dimensional vector and L2-normalised so that dot product equals cosine similarity.
3. A greedy centroid-merging algorithm initialises each position as a singleton cluster, then merges any two clusters whose centroids exceed a cosine threshold (θ = 0.85 for the primary operating level).
4. Iteration continues until no further merges occur, yielding stable concept clusters.
5. The representative position for each cluster is the FEN whose embedding is closest to the centroid.

This process is entirely unsupervised — the network was never shown a human endgame taxonomy. The structural regularities the filters learned to generalise WDL prediction happen to correspond to the same conceptual distinctions human experts use.

---

## Adaptive Profiling (Conceptual)

The notebook's database and retrieval functions are the building blocks for the full adaptive system described in the paper. The profiling layer (not yet implemented in this notebook) would:

- Maintain per-cluster accuracy `a_k = c_k / n_k` and mean response latency across sessions
- Flag a cluster as a weakness when `a_k < 0.60` and `n_k ≥ 10`
- Use cosine retrieval (threshold 0.85) to surface the next puzzle from the weakest flagged cluster, with an exploration parameter ε for breadth of exposure

---

## Notes on Unused Sections

The notebook contains two sections that were explored but set aside:

- **Inflated Syzygy Categorisation** — a position sampler that probes tablebase files directly. The full pipeline would require downloading all 3–7 piece `.rtbw` files, which exceeded practical time budgets during development.
- **Syzygy Probing and Pruning** — a more targeted sampler with bishop-colour filtering and WDL draw exclusion. Useful if you want to regenerate the training data from scratch, but not required to run inference or retrieval.

---

## Citation

If you use this framework in your work, please cite:

```
Kumar, N. S., Idhikash, J., Shreenidhi, S. R., & Nisha, J. O. S. (2026).
A Framework for Concept-Level Assessment and Adaptive Training in Solved Chess Endgames.
VIT Chennai, School of Computer Science and Engineering.
```

---

## Acknowledgements

- [Lichess](https://lichess.org/api) for the open puzzle database
- [Syzygy tablebases](https://syzygy-tables.info) for indisputable endgame ground truth
- [python-chess](https://python-chess.readthedocs.io) for board manipulation and tablebase probing
