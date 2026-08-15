# Multimodal Architecture: Integrating Kronecker Text with Direct Image/Audio Patching

## 1. Architectural Overview

Almost all the LLM uses Vision encoder or Audio Encoder.These are huge and increase the model size drastically . I think best way to compliment light weight Kronecker(text) is to use GEMMA 4 12B style image and audio processing and simply concat the modalities before giving to decoder. 

To natively support images and audio while leveraging the parameter efficiency of Kronecker embeddings for text, we utilize a **multi-branch embedder architecture**. Instead of forcing all modalities through the exact same micro-byte operation, text, images, and audio are processed through their own specialized, encoder-free embedder branches. 

These branches project the raw data from each modality into a shared hidden dimension ($D$). Once projected, the sequences are linearly concatenated and passed directly into the core Transformer decoder.

---

## 2. Modality-Specific Embedder Branches

### A. Text Branch (Kronecker Embeddings)
*   **Input:** BPE Subwords.
*   **Processing:** Standard Kronecker character-position factorization. The subword is broken into UTF-8 bytes, combined with their internal positional embedding, and linearly projected to the model dimension $D$.

### B. Image Branch (Direct Patch Embedder)
Instead of a complex Vision Transformer, we process raw pixels directly through a lightweight sequence of normalizations and linear projections, explicitly injecting spatial awareness.

![Image Embedder Architecture](image (1).jpg)

*   **Patching & Flattening:** The image is sliced into discrete patches (e.g., $48 \times 48$). The RGB channels of each patch are flattened into a single vector ($48 \times 48 \times 3 = 6,912$ pixels).
*   **Pre-Normalization:** The flattened raw patch is passed through a **LayerNorm**.
*   **Linear Projection:** A single linear layer projects the raw pixel vector (from dimension 6,912) up to the model's hidden dimension $D$ (e.g., 3,840).
*   **Mid-Normalization:** The projected vector undergoes a second **LayerNorm**.
*   **Positional Embedding Addition:** To provide spatial context, **independent $X$ and $Y$ coordinate embeddings** are added to the projected patch. This allows the model to know exactly where the $48 \times 48$ patch originated from the original 2D image grid.
*   **Post-Normalization:** A final **LayerNorm** is applied before concatenation.

### C. Audio Branch (Direct Waveform/Spectrogram Embedder)
Audio follows an identical architectural philosophy to the image branch, adapting only the coordinate geometry.

*   **Slicing & Flattening:** Raw audio waveforms (or 2D Mel Spectrograms) are sliced into discrete frames/patches and flattened.
*   **Pre-Normalization:** A **LayerNorm** is applied to the raw flattened slice.
*   **Linear Projection:** Projected to the shared hidden dimension $D$.
*   **Mid-Normalization:** A second **LayerNorm**.
*   **Positional Embedding Addition:** **Temporal positional embeddings** (and frequency embeddings if using spectrograms) are added to give the slice its location in time.
*   **Post-Normalization:** A final **LayerNorm**.

---

## 3. Sequence Concatenation and the Decoder

The true power of this architecture lies in what happens next. The output of all three branches—Kronecker text tokens, projected image patches, and projected audio frames—now exist in the exact same vector space $D$.

1.  **Flattening:** The 2D grids of images and 1D/2D grids of audio are flattened into 1D token sequences.
2.  **Concatenation:** The sequences are interleaved and appended together:
    $$ Sequence = [\dots, \Phi_{text}(T_1), \Phi_{image}(P_1), \Phi_{audio}(A_1), \dots] $$
3.  **Decoder:** This single, unified sequence is fed directly into the Transformer decoder. The self-attention layers naturally learn to route information across text, visual patches, and acoustic slices simultaneously.

By treating the modalities separately during embedding but uniformly during decoding, we achieve robust multimodal understanding without the extreme latency of deep external encoders.

---

## 4. Design Note: The Codebook (VQ) (VQ-VAE-2 style, Need to think more on this)

A natural question is whether the image branch should mirror the **Kronecker text codec more literally**. Text works by turning each token into a set of *discrete symbols* (UTF-8 bytes, each an integer in $0$–$255$) and placing sparse "spikes" in a structured vector. We could force images into the same mold using a **codebook**.

### A. How the codebook version would work

*   **Sub-dividing the patch:** Each $48 \times 48 \times 3$ patch is split into a sub-grid — e.g. a $4 \times 4$ grid of sixteen $12 \times 12 \times 3$ cells.
*   **Quantization:** Every cell is compared against a **256-entry codebook** (a fixed color palette, or a *learned* VQ-VAE-style table of prototype vectors) and replaced by the index ($0$–$255$) of its nearest entry. This index is the image's stand-in for "which byte."
*   **Kronecker construction:** Each cell now behaves exactly like a byte at a position. We place one spike per cell at coordinate $\text{code} \cdot N_{pos} + \text{pos}$ with value $1/\sqrt{N_{pos}}$, producing a sparse vector in $\mathbb{R}^{256 \cdot N_{pos}}$ (e.g. $256 \times 16 = 4{,}096$). This is then z-normalized and linearly projected to $D$.

The result would be **structurally identical to a 16-"byte" text token** — the same sparse spikes, the same $1/\sqrt{L}$ scaling, and the same byte-locality property that makes Kronecker embeddings attractive for text.

### B. Why we do *not* use it

Despite the conceptual elegance, the codebook approach is **strictly worse for continuous pixel data**. We deliberately reject it for three reasons:

*   **It is lossy by construction.** Text loses nothing when a byte maps to one of 256 values — a byte *is* exactly one of 256 symbols. An image cell, however, is a continuous $12 \times 12 \times 3 = 432$-dimensional vector, and quantizing it to a single index out of 256 collapses those 432 real numbers into ~8 bits. Visually distinct cells routinely collide onto the same code. Our direct projection keeps **all $6{,}912$ pixel values** intact.
*   **It adds a module we are trying to delete(Extra encoder that can be avoided).** A fixed palette is too crude to be useful; a good codebook must be *learned* (VQ), which reintroduces exactly the kind of extra trainable component the encoder-free philosophy exists to remove. Our `Flatten → LayerNorm → Linear` branch needs **no codebook at all**.
*   **Discreteness buys nothing here.** Bytes are discrete because *language* is discrete. Forcing discreteness onto pixels — which are inherently continuous — discards information for an aesthetic match, not a modeling gain. The single linear projection already learns whatever structure the pixels contain.

The trade-off in one glance:

| | Codebook (VQ) | Direct Projection (**ours**) |
|---|---|---|
| Each cell becomes | 1 discrete code ($0$–$255$) | its 432 raw pixel values |
| Codec vector | sparse spikes | dense |
| Extra component | yes (learned VQ codebook) | **none** |
| Information loss | yes (432-D → 1 of 256) | **none** |
| Mirrors Kronecker text codec | yes | no |

**Conclusion.** The codebook is the right tool when the underlying alphabet is genuinely discrete (text), and the wrong tool when it is continuous (pixels, audio samples). We therefore retain the **dense, lossless direct-projection** branch from Section 2 and keep the codebook only as a documented alternative — not the chosen design.
