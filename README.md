# EEG-to-Text Translation Using Subject-Aware Neural Encoding and BART

An experimental brain–computer interface (BCI) research project that investigates the reconstruction of written sentences from electroencephalography (EEG) features recorded during natural reading. The notebook combines subject-specific neural encoding, sequence modeling, pretrained language generation, and exploratory EEG visualization using the Zurich Cognitive Language Processing (ZuCo) datasets.

**Status:** Research prototype · Offline EEG decoding · Notebook-based implementation

## Overview

EEG signals are noisy, high-dimensional, and vary across individuals. This project explores a two-stage approach to mapping word-level EEG features into the embedding space of BART and subsequently generating text through parameter-efficient fine-tuning. It also provides visual tools for exploring frequency-band activity and the structure of EEG feature vectors.

## Key Features

- Word-level EEG representation using 105 channels across eight frequency sub-bands (840 features).
- Subject-specific linear projections to account for inter-participant variability.
- Bidirectional LSTM and Transformer-based brain encoder.
- Pretrained BART-large for sequence-to-sequence text generation.
- Two-stage training: embedding alignment followed by LoRA fine-tuning.
- EEG power heatmaps, scalp topographies, word-level power overlays, UMAP projections, and training curves.
- Validation using MSE, cosine similarity, cross-entropy loss, BLEU, and ROUGE-1.

## Architecture

```mermaid
flowchart TD
    A[ZuCo EEG and reading trials] --> B[TRT feature extraction and normalization]
    B --> C[Token-aligned EEG: 56 x 840]
    S[Subject ID] --> D[Subject-specific projection]
    C --> D
    D --> E[Two-layer bidirectional LSTM]
    E --> F[Six-layer Transformer encoder]
    F --> G[Layer normalization: 56 x 1024]
    G --> H[Pretrained BART-large]
    H --> I[Beam-search text generation]
    T[Reference text] --> J[BART token embeddings]
    J -. Phase 1 alignment .-> G
    T -. Phase 2 supervision .-> H
```

| Component | Implementation |
| --- | --- |
| Subject layer | Learned projection from 840 to 1024 dimensions for each of 30 subject IDs |
| BiLSTM | 2 layers, 512 hidden units per direction, dropout 0.2 |
| Transformer encoder | 6 layers, 8 attention heads, 4096-dimensional feed-forward network, dropout 0.1 |
| Language model | `facebook/bart-large` |
| Generation | Beam search with 4 beams and early stopping |

The notebook reports approximately 114.0M brain encoder parameters and 509.2M BART parameters (623.2M total before LoRA injection). These are recorded runtime counts, not independently benchmarked counts.

## Dataset

The project uses preprocessed pickle files from ZuCo 1.0 and ZuCo 2.0, containing EEG features associated with reading tasks and corresponding reference sentences.

| Dataset | Task | Expected filename |
| --- | --- | --- |
| ZuCo 1.0 | Normal Reading (NR) | `task2-NR-1.0-dataset.pickle` |
| ZuCo 1.0 | Sentiment Reading (SR) | `task1-SR-1.0-dataset.pickle` |
| ZuCo 1.0 | Task-Specific Reading (TSR) | `task3-TSR-1.0-dataset.pickle` |
| ZuCo 2.0 | Normal Reading (NR) | `task2-NR-2.0-dataset.pickle` |

Recorded dataset split (random trial-level split, seed 42):

| Split | Samples |
| --- | ---: |
| Training | 15,113 |
| Validation | 1,889 |
| Test | 1,890 |
| **Total** | **18,892** |

### Preprocessing

1. Flatten subject-grouped reading trials and retain subject identifiers.
2. Extract Total Reading Time (TRT) EEG features from eight sub-bands: theta 1/2, alpha 1/2, beta 1/2, and gamma 1/2.
3. Concatenate 105 channel values per band into an 840-dimensional vector.
4. Replace non-finite values and malformed or missing band values with zeros; apply per-vector Z-score normalization when variance is nonzero.
5. Tokenize reference sentences with the BART tokenizer and heuristically align word EEG vectors to subword positions.
6. Pad or truncate sequences to 56 positions and encode subject IDs.

## Training Strategy

### Phase 1 — Brain-to-language embedding alignment

Freeze BART and train the brain encoder to approximate BART input token embeddings. The loss is computed over non-padding token positions:

`L = MSE(predicted, target) + 0.1 × (1 − mean cosine similarity)`

Training uses AdamW, cosine annealing, and gradient clipping. This phase is intended to bring EEG-derived representations closer to the language model's embedding space.

### Phase 2 — EEG-conditioned text generation

Inject Low-Rank Adaptation (LoRA) adapters into BART attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) and optimize the brain encoder together with the trainable adapters using the sequence generation loss. CUDA mixed precision and gradient scaling are used to reduce memory pressure.

| Hyperparameter | Phase 1 | Phase 2 |
| --- | --- | --- |
| Epochs | 20 | 20 |
| Batch size | 8 | 8 |
| Learning rate | 5e-5 | 1e-4 |
| Optimizer | AdamW | AdamW |
| Gradient clipping | 1.0 | 1.0 |
| LoRA rank / alpha / dropout | — | 16 / 64 / 0.05 |

## Experimental Results

The following values are taken from the saved notebook outputs. They are validation metrics, not independent test-set results.

| Metric | Epoch 1 | Epoch 20 |
| --- | ---: | ---: |
| Phase 1 training MSE | 0.7946 | 0.0050 |
| Phase 1 validation MSE | 0.6276 | 0.0050 |
| Phase 1 validation cosine similarity | 0.1187 | 0.4059 |
| Phase 2 training loss | 1.2628 | 0.3484 |
| Phase 2 validation loss | 0.9488 | 0.5271 |
| Phase 2 BLEU | 0.0095 | 0.0101 |
| Phase 2 ROUGE-1 | 0.1282 | 0.1637 |

The highest recorded validation BLEU was 0.0105 (epoch 11), and the lowest phase 2 validation loss was 0.4962 (epoch 14). Although embedding alignment improved, generated sentences frequently differed substantially from reference sentences and sometimes repeated similar templates. The low BLEU and ROUGE-1 scores indicate that reliable sentence reconstruction has not yet been achieved.

## EEG Visualization

| Visualization | Purpose |
| --- | --- |
| Frequency power heatmap | Compare normalized sentence-level power across 105 channels and eight bands |
| Word-level power overlay | Explore relative beta/gamma TRT power across words |
| Scalp topography | Display approximate spatial distributions of alpha and gamma power using MNE |
| UMAP projection | Explore 840-dimensional EEG vectors in two dimensions, colored by word length |
| Interactive Plotly scatter | Inspect word, subject, and word-length metadata |
| EEG cosine similarity heatmap | Compare nonzero token-level EEG feature vectors |
| Learning curves | Track alignment and generation metrics across epochs |

The recorded UMAP run extracted 51,089 valid word vectors. These visualizations are exploratory: frequency power is not a validated direct measure of attention, feature similarity does not establish semantic similarity, and the scalp maps require verification of the channel-to-electrode mapping.

## Technology Stack

- **Deep learning:** Python, PyTorch, Hugging Face Transformers, PEFT (LoRA)
- **Data processing:** NumPy, pandas, scikit-learn
- **EEG analysis and visualization:** MNE, Matplotlib, Seaborn, UMAP, Plotly
- **Evaluation:** Hugging Face Evaluate, BLEU, ROUGE, NLTK
- **Environment:** Jupyter Notebook / Kaggle, CUDA-enabled GPU

## Getting Started

### 1. Install dependencies

```bash
python -m pip install torch transformers peft evaluate rouge_score nltk numpy pandas scikit-learn matplotlib seaborn mne umap-learn plotly tqdm jupyter ipython
```

Install a CUDA-compatible PyTorch build for your environment. Exact dependency versions are not pinned in the supplied notebook; compatibility may require adjustments. Internet access or cached model and metric assets is needed for Hugging Face downloads.

### 2. Prepare the data

Obtain the corresponding preprocessed ZuCo pickle files under their applicable data access terms. Only load trusted pickle files, as deserialization can execute arbitrary code.

The notebook expects the following Kaggle layout:

```text
/kaggle/input/
├── zuco-1-nr/task2-NR-1.0-dataset.pickle
├── zuco-1-sr/task1-SR-1.0-dataset.pickle
├── zuco-1-tsr/task3-TSR-1.0-dataset.pickle
└── zuco-2/task2-NR-2.0-dataset.pickle
```

For local execution, update `CONFIG['dataset_paths']` and the hard-coded paths in the exploratory visualization cells.

### 3. Run the notebook

```bash
jupyter notebook finalminorwithvisu.ipynb
```

Run the cells in order to inspect the data, generate visualizations, initialize the model and data loaders, train both phases, and plot the learning curves. The generation training code uses CUDA-specific automatic mixed precision; CPU execution requires modifications. A GPU with sufficient memory is recommended given the model size.

## Repository Structure

```text
.
├── finalminorwithvisu.ipynb   # Data exploration, architecture, training and evaluation
└── README.md                # Project documentation
```

The supplied notebook does not include a standalone inference application, exported checkpoints, or a dependency lockfile.

## Limitations and Future Work

- **Reference-dependent alignment:** Current EEG preprocessing uses reference-text tokenization to determine EEG positions. Training also uses a reference-derived attention mask, while beam generation omits it. Build an EEG-only alignment and masking pipeline for realistic inference.
- **Evaluation leakage risk:** Random trial-level splitting may place repeated sentences or the same subjects in multiple splits. Evaluate with sentence-disjoint and subject-disjoint splits.
- **Generation quality:** Improve grounding in EEG signals and compare against shuffled-EEG, zero-EEG, and language-model-only baselines.
- **Loss masking:** Replace padding label IDs with `-100` during generation training so padded positions do not contribute to the loss.
- **Signal interpretation:** Validate electrode mappings and avoid treating band power or EEG similarity as direct evidence of attention or semantics.
- **Reproducibility:** Pin dependencies, set all random seeds, export checkpoints, and report final held-out test metrics.

This is an offline research prototype, not a real-time mind-reading system or a clinically validated communication tool.

## Acknowledgments

- Zurich Cognitive Language Processing (ZuCo) dataset creators and participants.
- BART: Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension* (2020).
- LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2022).
- The notebook labels its brain encoder as Amrani-inspired; the exact paper citation should be added once confirmed.

No project license was supplied. Confirm the repository license and dataset redistribution terms before publishing or redistributing the project.
