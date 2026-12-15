# Transformer from Scratch (PyTorch)

A clean, modular, from-scratch PyTorch implementation of the **Encoder–Decoder Transformer** architecture introduced in [*Attention Is All You Need* (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762), configured for **English-to-Italian (`en` → `it`) neural machine translation** on the `Helsinki-NLP/opus_books` parallel corpus.

Designed for architectural study, ablation experiments, and research prototyping, every core component—scaled dot-product attention, multi-head projection, sinusoidal positional encoding, custom layer normalization, causal/padding masking, teacher-forced training, and autoregressive greedy decoding—is implemented explicitly without relying on `torch.nn.Transformer` or high-level sequence-to-sequence wrappers.

## Repository Structure

| Path | Role | Key Components |
| :--- | :--- | :--- |
| `model.py` | Core architecture | `InputEmbeddings`, `PositionalEncoding`, `LayerNormalization`, `FeedForwardBlock`, `MultiHeadAttentionBlock`, `ResidualConnection`, `EncoderBlock`, `Encoder`, `DecoderBlock`, `Decoder`, `ProjectionLayer`, `Transformer`, `build_transformer` |
| `dataset.py` | Data pipeline & masking | `BilingualDataset`, `casual_mask` (padding + causal attention masks, teacher-forcing alignment) |
| `train.py` | Training, validation & decoding | `train_model`, `get_ds`, `get_or_build_tokenizer`, `get_model`, `run_validation`, `greedy_decode` |
| `config.py` | Hyperparameters & paths | `get_config`, `get_weights_file_path` |
| `train_colab.ipynb` | Cloud GPU runner | Google Colab notebook mounting Drive, installing dependencies, launching TensorBoard, and running `train.py` |
| `tokenizer_en.json` | Pre-built English tokenizer | Word-level tokenizer (`Whitespace` pre-tokenizer, `min_frequency=2`, 15,698 tokens) |
| `tokenizer_it.json` | Pre-built Italian tokenizer | Word-level tokenizer (`Whitespace` pre-tokenizer, `min_frequency=2`, 22,463 tokens) |
| `.gitignore` | Artifact exclusions | Excludes `.venv/`, `__pycache__/`, `runs/`, and `weights/` |

## Architecture & Mathematical Formulation

The model follows a 6-layer Encoder–Decoder stack (`N = 6`, `d_model = 512`, `h = 8`, `d_ff = 2048`, `dropout = 0.1`) using a **Pre-LayerNorm (Pre-LN)** residual topology.

### High-Level Data Flow

```mermaid
flowchart LR
    SRC["Source Tokens<br/>(B, 350)"] --> SE["InputEmbeddings<br/>× √d_model"] --> SP["PositionalEncoding<br/>+ Dropout"] --> ENC["Encoder × 6<br/>Pre-LN MHA + FFN"] --> ENORM["Final LayerNorm"]
    TGT["Target Tokens<br/>(B, 350)"] --> TE["InputEmbeddings<br/>× √d_model"] --> TP["PositionalEncoding<br/>+ Dropout"] --> DEC["Decoder × 6<br/>Masked MHA + Cross-MHA + FFN"]
    ENORM -->|"Keys & Values (K, V)"| DEC
    DEC --> DNORM["Final LayerNorm"] --> PROJ["ProjectionLayer<br/>Linear + LogSoftmax"] --> OUT["Log-Probabilities<br/>(B, 350, 22463)"]
```

### 1. Scaled Input Embeddings (`InputEmbeddings`)

Token indices $x \in \{0, \dots, V-1\}^{B \times L}$ are mapped to dense vectors in $\mathbb{R}^{d_{\text{model}}}$ and scaled by $\sqrt{d_{\text{model}}}$ so embedding magnitudes remain balanced against the $[-1, 1]$ sinusoidal positional encodings:

$$E(x) = \text{Embedding}(x) \cdot \sqrt{d_{\text{model}}}$$

### 2. Sinusoidal Positional Encoding (`PositionalEncoding`)

Fixed (non-trainable) sinusoidal encodings are precomputed once and registered as a module buffer `pe` of shape `(1, seq_len, d_model)`:

$$\text{PE}_{(pos, 2i)} = \sin\!\left(pos \cdot \exp\!\left(-\frac{2i \ln(10000)}{d_{\text{model}}}\right)\right), \qquad \text{PE}_{(pos, 2i+1)} = \cos\!\left(pos \cdot \exp\!\left(-\frac{2i \ln(10000)}{d_{\text{model}}}\right)\right)$$

During `forward`, the buffer is sliced to the active sequence length (`self.pe[:, :x.shape[1], :]`), added to the scaled embeddings with `requires_grad_(False)`, and regularized with dropout.

### 3. Multi-Head Scaled Dot-Product Attention (`MultiHeadAttentionBlock`)

Given inputs $(Q, K, V)$ of shape `(B, L, d_model)`, linear projections $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ split representations across $h = 8$ heads of dimension $d_k = d_{\text{model}} / h = 64$, yielding `(B, h, L, d_k)`:

$$\text{Attention}(Q, K, V) = \text{Dropout}\!\left(\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)\right) V$$

where masked positions (`mask == 0`) are filled with $-10^9$ prior to softmax. Head outputs are concatenated back to `(B, L, d_model)` and projected via $W_O$.

> **Research Instrumentation:** Every `MultiHeadAttentionBlock` caches the post-softmax (and post-dropout during training) attention tensor on `self.attention_scores` with shape `(B, h, L_q, L_k)`, enabling direct extraction of per-head self-attention and cross-attention maps after any forward pass.

### 4. Pre-LN Residual Connections & Custom Layer Normalization

Each sublayer is wrapped by `ResidualConnection`:

$$\text{Residual}(x, \mathcal{F}) = x + \text{Dropout}\!\left(\mathcal{F}(\text{LayerNorm}(x))\right)$$

`LayerNormalization` normalizes across the feature axis (`dim=-1`) using scalar learnable parameters $\alpha \in \mathbb{R}^1$ and $\beta \in \mathbb{R}^1$ ($\epsilon = 10^{-6}$):

$$\text{LayerNorm}(x) = \alpha \cdot \frac{x - \mu(x)}{\sigma(x) + \epsilon} + \beta$$

Both `Encoder` and `Decoder` apply an additional final `LayerNormalization` after the $N$-th block.

### 5. Position-Wise Feed-Forward Network (`FeedForwardBlock`)

Applied identically at every sequence position:

$$\text{FFN}(x) = W_2 \left(\text{Dropout}\!\left(\text{ReLU}(W_1 x + b_1)\right)\right) + b_2, \qquad d_{\text{model}} = 512 \rightarrow d_{\text{ff}} = 2048 \rightarrow d_{\text{model}} = 512$$

### 6. Output Projection (`ProjectionLayer`)

Maps decoder representations from `(B, L, d_model)` to `(B, L, V_tgt)` and applies `torch.log_softmax(dim=-1)`. All weight matrices with `dim() > 1` are initialized via **Xavier uniform initialization** (`nn.init.xavier_uniform_`) inside `build_transformer`.

## Parameter Count Breakdown

For the default `en → it` configuration (`V_src = 15,698`, `V_tgt = 22,463`, `d_model = 512`, `N = 6`, `h = 8`, `d_ff = 2048`):

| Component | Per-Block / Unit Formula | Trainable Parameters | Share |
| :--- | :--- | ---: | ---: |
| Source `InputEmbeddings` | $15{,}698 \times 512$ | 8,037,376 | 10.69% |
| Target `InputEmbeddings` | $22{,}463 \times 512$ | 11,501,056 | 15.30% |
| `Encoder` (6 × `EncoderBlock` + final LN) | $6 \times (1{,}050{,}624 + 2{,}099{,}712 + 4) + 2$ | 18,902,042 | 25.15% |
| `Decoder` (6 × `DecoderBlock` + final LN) | $6 \times (2 \times 1{,}050{,}624 + 2{,}099{,}712 + 6) + 2$ | 25,205,798 | 33.53% |
| `ProjectionLayer` | $512 \times 22{,}463 + 22{,}463$ | 11,523,519 | 15.33% |
| **Total Trainable Parameters** | | **75,169,791** | **100.00%** |

Non-trainable buffers: two sinusoidal `pe` tables of `350 × 512 = 179,200` floats each (358,400 floats total).

## Data Pipeline, Tokenization & Masking

### Dataset & Split
- **Corpus:** `Helsinki-NLP/opus_books`, language pair `en-it` (`split='train'`), loaded via Hugging Face `datasets`.
- **Partitioning:** 90% training / 10% validation via `torch.utils.data.random_split`.
- **Batching:** Training uses `batch_size = 8` with `shuffle = True`; validation uses `batch_size = 1` with `shuffle = True`.

### Tokenization
`get_or_build_tokenizer` loads `tokenizer_{lang}.json` if present, or trains a `WordLevel` tokenizer using `Whitespace` pre-tokenization and `min_frequency = 2`.

| Language | File | Vocabulary Size | Special Tokens & IDs |
| :--- | :--- | ---: | :--- |
| English (`en`) | `tokenizer_en.json` | 15,698 | `[UNK]=0`, `[PAD]=1`, `[SOS]=2`, `[EOS]=3` |
| Italian (`it`) | `tokenizer_it.json` | 22,463 | `[UNK]=0`, `[PAD]=1`, `[SOS]=2`, `[EOS]=3` |

### Sequence Formatting & Teacher Forcing (`BilingualDataset`)
Every pair is padded to a fixed `seq_len = 350`. Sequences exceeding `seq_len - 2` (source) or `seq_len - 1` (target) raise `ValueError('Sentence is too long')`.

| Tensor | Layout | Shape | Purpose |
| :--- | :--- | :--- | :--- |
| `encoder_input` | `[SOS]`, $x_1, \dots, x_m$, `[EOS]`, `[PAD]`, … | `(350,)` | Source sequence fed to Encoder |
| `decoder_input` | `[SOS]`, $y_1, \dots, y_n$, `[PAD]`, … | `(350,)` | Shifted-right target sequence for teacher forcing |
| `label` | $y_1, \dots, y_n$, `[EOS]`, `[PAD]`, … | `(350,)` | Next-token ground truth for loss computation |
| `encoder_mask` | `encoder_input != [PAD]` | `(1, 1, 350)` | Prevents attention to source padding tokens |
| `decoder_mask` | `(decoder_input != [PAD]) & casual_mask(350)` | `(1, 350, 350)` | Blocks both target padding and future tokens ($j > i$) |

## Training, Optimization & Decoding

### Default Hyperparameters (`config.py`)

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `batch_size` | `8` | Training mini-batch size |
| `num_epochs` | `20` | Total training epochs |
| `lr` | `1e-4` | Constant Adam learning rate (`eps = 1e-9`) |
| `seq_len` | `350` | Maximum sequence length for source and target |
| `d_model` | `512` | Embedding and hidden representation dimension |
| `N` / `h` / `d_ff` / `dropout` | `6` / `8` / `2048` / `0.1` | Set via `build_transformer` defaults in `model.py` |
| `lang_src` / `lang_tgt` | `"en"` / `"it"` | Source and target language codes |
| `model_folder` / `model_basename` | `"weights"` / `"tmodel"` | Checkpoint directory and filename prefix (`weights/tmodel{epoch:02d}.pt`) |
| `preload` | `None` | Optional epoch string (e.g. `"04"`) to resume training |
| `experiment_name` | `"runs/tmodel"` | TensorBoard log directory |

### Loss & Device Dispatch
- **Objective:** `nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.1)` evaluated across flattened `(B * seq_len, V_tgt)` predictions and `(B * seq_len,)` labels.
- **Hardware Acceleration:** Automatically selects backends in priority order: **Intel XPU (`xpu`) → NVIDIA CUDA (`cuda`) → CPU (`cpu`)**.
- **Checkpointing:** After each epoch, saves `epoch`, `model_state_dict`, `optimizer_state_dict`, and `global_step` to `weights/tmodel{epoch:02d}.pt`.

### Inference (`greedy_decode`)
At the end of every epoch, `run_validation` runs greedy autoregressive decoding on 2 validation samples:
1. Computes `encoder_output = model.encode(source, source_mask)` once and caches it.
2. Seeds `decoder_input` with `[SOS]`.
3. Iteratively constructs a causal mask of current length $t$, decodes `out = model.decode(...)`, projects the final step `out[:, -1]`, and appends $\arg\max_v P(y_t = v \mid y_{<t}, x)$.
4. Terminates when `[EOS]` is emitted or `max_len` (`350`) is reached.

## Quickstart

### 1. Environment Setup

```bash
git clone [https://github.com/Joshan2007/Transformer.git](https://github.com/Joshan2007/Transformer.git)
cd Transformer
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install torch datasets tokenizers tensorboard tqdm
```

### 2. Local Training

```bash
python train.py
```

### 3. Monitor Training with TensorBoard

```bash
tensorboard --logdir runs/tmodel
```

### 4. Resume from a Checkpoint

In `config.py`, set `"preload"` to the two-digit epoch string of the saved checkpoint (for example, `"09"` loads `weights/tmodel09.pt` and resumes at epoch `10`):

```python
"preload": "09",
```

### 5. Training on Google Colab (T4 GPU)

Upload or sync the repository to `/content/drive/MyDrive/Transformer` and run `train_colab.ipynb` in sequence. Checkpoints (`weights/`) and TensorBoard logs (`runs/tmodel/`) persist directly to Google Drive.

## Implementation Notes & Differences from Vaswani et al. (2017)

When using this codebase as a research baseline or comparing numbers against published literature, note the following exact implementation details:

| Aspect | Vaswani et al. (2017) | This Implementation | Research Implication |
| :--- | :--- | :--- | :--- |
| **Residual Norm Placement** | Post-LN: $\text{LN}(x + \mathcal{F}(x))$ | Pre-LN: $x + \mathcal{F}(\text{LN}(x))$ + final LN | Improved gradient stability at initialization; converges without mandatory LR warmup (Xiong et al., 2020). |
| **LayerNorm Parameters** | Per-feature $\gamma, \beta \in \mathbb{R}^{d_{\text{model}}}$; biased variance | Scalar $\alpha, \beta \in \mathbb{R}^1$; unbiased sample std (`torch.std`) | Uses 2 learnable parameters per norm instead of $2 d_{\text{model}} = 1{,}024$; slightly different variance scaling. |
| **Learning Rate Schedule** | Noam inverse-sqrt schedule with 4,000-step warmup, $\beta_2 = 0.98$ | Constant Adam `lr = 1e-4`, default $\beta_2 = 0.999$, `eps = 1e-9` | Simpler baseline; adding warmup + decay is a natural first ablation. |
| **Weight Tying** | Shared weights between embeddings and output projection | Independent `src_embed`, `tgt_embed`, and `projection_layer` | Increases trainable parameters by ~11.5M compared to tying `tgt_embed` and `projection_layer`. |
| **Tokenization** | Shared BPE / WordPiece subwords | Separate `WordLevel` (`Whitespace`, `min_frequency=2`) | Keeps word-level attention alignments directly readable, but increases `[UNK]` rate on rare inflections. |
| **Projection & Loss** | Raw logits → `CrossEntropyLoss` | `log_softmax` in `ProjectionLayer` → `CrossEntropyLoss` | Mathematically equivalent since $\text{softmax}(\log\text{softmax}(z)) = \text{softmax}(z)$, with one extra log-softmax op per step. |
| **Evaluation & Seeding** | Beam search + corpus BLEU | Greedy decoding on 2 validation examples; unseeded `random_split` | Fast qualitative sanity check; add fixed seeds and sacreBLEU/chrF for reproducible benchmarking. |

## Research & Ablation Ideas

Because every module in `model.py` and `dataset.py` is decoupled, this repository is well suited for controlled experiments such as:

- **Attention Visualization:** Hook or read `block.self_attention_block.attention_scores` and `block.cross_attention_block.attention_scores` after `model.eval()` forward passes to inspect head specialization and source–target alignment.
- **Architectural Ablations:** Swap `LayerNormalization` for `RMSNorm` or standard per-feature `nn.LayerNorm`; toggle Pre-LN vs. Post-LN; replace sinusoidal `PositionalEncoding` with RoPE or ALiBi; tie `tgt_embed.embedding.weight` with `projection_layer.proj.weight`.
- **Decoding & Metrics:** Extend `greedy_decode` with beam search and length penalty, and log corpus-level BLEU, chrF, and validation perplexity to TensorBoard.
- **Subword Tokenization:** Swap `WordLevel` for `BPE` or `Unigram` in `get_or_build_tokenizer` to quantify `[UNK]` reduction and translation quality gains on `opus_books`.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS 2017). [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). *On Layer Normalization in the Transformer Architecture*. ICML 2020. [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
- Tiedemann, J. (2012). *Parallel Data, Tools and Interfaces in OPUS*. LREC 2012 (`Helsinki-NLP/opus_books`).
