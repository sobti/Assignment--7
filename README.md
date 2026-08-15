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

### B. How this aligns with the Kronecker style

The mapping above is not a loose analogy — it is *exact*, because text and the codebook image cell are built from the **same Kronecker factorization**: *(which symbol) $\otimes$ (which position)*.

*   **Text.** A token's vector factors as a Kronecker product of a **byte-identity** factor (a one-hot over the 256 UTF-8 values) and a **position** factor (which slot the byte occupies). The spike placed at $\text{code} \cdot N_{pos} + \text{pos}$ is literally one entry of that outer product.
*   **Codebook image.** The *code index* replaces the byte value and the *cell coordinate* replaces the byte position. Each cell's spike sits at the identical location $\text{code} \cdot N_{pos} + \text{pos}$ in $\mathbb{R}^{256 \cdot N_{pos}}$ — the same outer-product layout, with a **learned visual alphabet** substituted for the fixed UTF-8 one.

So the $4{,}096$-dim sparse patch vector is exactly $\text{Kron}(\text{code space}_{256},\ \text{position space}_{16})$ — the same mathematical object the text branch emits, inheriting its $1/\sqrt{L}$ scaling, z-normalization, and byte-locality property. The **only** change is the alphabet: *UTF-8 bytes → VQ prototype indices*. That tight structural match is precisely what makes the codebook tempting for image parity, and is why it is worth documenting even though Section 4C rejects it on information-loss and extra-module grounds.

### C. Why we do *not* use it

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

---

## 5. Design Note: Alternate Audio Representation (RVQ / Neural-Codec Tokens)

Section 4 argued against a **single** codebook for continuous data. Audio deserves a separate note, because the discrete route we rejected for images is — in a stronger, multi-stage form — the *dominant* representation for audio in current systems. We record it here as the primary documented alternative to the Section 2C direct-projection branch, along with an honest account of why it is compelling and why we still default to direct projection.

### A. Why plain VQ fails for audio, and RVQ fixes it

A single codebook cannot describe an audio frame at a useful bitrate: to be faithful it would need an astronomically large table. **Residual Vector Quantization (RVQ)** — the scheme behind Google's SoundStream and Meta's **EnCodec**, and the tokenizer under generative models like MusicGen and AudioLM — sidesteps this with a *cascade* of small codebooks rather than one big one:

1.  Quantize the encoder frame with codebook #1 → index₁.
2.  Compute the **residual** (frame − chosen entry).
3.  Quantize that residual with codebook #2 → index₂.
4.  Repeat for $N$ stages; the final vector is the **sum** of all chosen entries.

Each frame is therefore described by **$N$ indices** (one per stage), a coarse-to-fine refinement rather than the single-index snap of Section 4. A typical config is 1024 entries per codebook with anywhere from ~2 to ~32 stages. The key property: the **number of stages is a bitrate dial** set at inference from one trained model — drop stages to compress harder, add stages for higher fidelity.

### B. How it would slot into our architecture

RVQ maps onto the Kronecker construction even more naturally than the image codebook did — an audio frame becomes a small *ordered stack of "bytes"* instead of a single one:

*   **Slicing:** Raw audio is sliced into frames exactly as in Section 2C.
*   **Quantization:** Each frame is passed through the $N$-stage RVQ, yielding $N$ indices (each $0$–$1023$).
*   **Kronecker construction:** The $N$ indices behave like $N$ ordered bytes-at-positions — one spike per stage at $\text{code} \cdot N_{stage} + \text{stage}$ — producing a sparse vector that is z-normalized and linearly projected to $D$. This is structurally an "$N$-byte token," directly analogous to the 16-"byte" image token in Section 4A.

Crucially, RVQ's multi-stage residual structure means it does **not** collapse a frame to ~8 bits the way the single 256-entry image codebook did — with enough stages it approaches lossless. This removes the *first* Section 4B objection (lossiness) for audio specifically.

### C. How this aligns with the Kronecker style (a tighter fit than images)

RVQ maps onto the Kronecker factorization *even more naturally* than the single-code image cell, because it is intrinsically **multi-symbol and ordered** — exactly like a multi-byte text token.

*   **Text token:** an ordered sequence of bytes, each with a position → embedding is $\text{Kron}(\text{byte-identity}_{256},\ \text{position})$.
*   **RVQ frame:** an ordered sequence of $N$ stage-codes, each with a stage index → embedding is $\text{Kron}(\text{code-identity}_{1024},\ \text{stage-position}_N)$, one spike per stage at $\text{code} \cdot N_{stage} + \text{stage}$.

The fit is arguably *cleaner* than the image case for two reasons:

*   **The stages carry a natural ordering.** Because each RVQ stage quantizes the residual left by the previous one, stage 0 is the coarse "most-significant byte" and each later stage is a finer correction — a genuine positional hierarchy, unlike the arbitrary raster order we had to impose on image cells.
*   **The symbols already exist.** An RVQ frame *is* a small stack of discrete codes straight from the codec, so no artificial sub-gridding is needed to manufacture "bytes" — the alphabet (stage-codes) and the positions (stage indices) are handed to us directly.

In Kronecker terms, audio's alphabet becomes **RVQ stage-codes** and its positions become **stage indices**, yielding the same sparse-spike, $1/\sqrt{L}$-scaled, byte-local structure the text branch depends on. Of the three modalities, audio-via-RVQ is the closest structural twin of the Kronecker text codec.

### D. Why we still default to direct projection

The remaining Section 4C objections survive, and they are the ones that matter for *our* goals:

*   **It reintroduces trainable modules we exist to delete.** RVQ is $N$ learned codebooks plus their training machinery (EMA codebook updates, commitment losses, dead-code replacement to fight codebook collapse). That is precisely the extra component the encoder-free philosophy is built to avoid. Our `Flatten → LayerNorm → Linear` branch needs none of it.
*   **Losslessness is bought with bits, which we already have for free.** RVQ only nears losslessness by spending more stages/bits; our dense projection keeps every sample intact at zero training cost.
*   **It is a two-stage pipeline.** RVQ codecs are trained separately (encoder + quantizer + decoder) and then frozen, versus our single end-to-end projection.

### E. Honest caveat

Unlike the image case, this is **not** a settled "wrong tool" verdict. SoundStream, EnCodec, and DAC all chose RVQ discreteness for audio and it works extremely well; discrete audio tokens are also what most current audio-generation stacks predict. Our preference for direct projection is a consequence of *this project's* specific goals — encoder-free, lossless, single-stage, minimal trainable parameters — not a general claim that RVQ is a poor representation for audio. If those goals ever relax (e.g. we want a compact discrete token stream to *generate* audio autoregressively, or to slash sequence length), **RVQ / EnCodec-style tokens are the first alternative to revisit.**

The trade-off in one glance:

| | RVQ / Neural-Codec Tokens | Direct Projection (**ours**) |
|---|---|---|
| Each frame becomes | $N$ discrete codes (e.g. $N$×1024) | its raw sample/spectrogram values |
| Codec vector | sparse spikes ($N$-byte-like) | dense |
| Information loss | small, tunable via # stages | **none** |
| Extra component | yes ($N$ learned codebooks + codec) | **none** |
| Bitrate control | yes (add/drop stages at inference) | n/a |
| Field-standard for audio | yes (EnCodec, SoundStream, DAC) | no |
| Mirrors Kronecker text codec | yes (ordered multi-byte) | no |

**Conclusion.** For audio the discrete route is genuinely viable — RVQ is the right answer when a compact, bitrate-tunable, generation-friendly token stream is the goal. We nonetheless retain the **dense, lossless, encoder-free direct-projection** branch from Section 2C as the default, and keep RVQ/EnCodec-style tokenization as the leading documented alternative should our design priorities shift.
