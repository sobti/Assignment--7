# Unified Multimodal Kronecker Embeddings: Direct-Patching with Learnable Spatial Parameters

## 1. The Core Principle: Universal Byte-Level Factorization

The Kronecker Embedding formulation elegantly replaces massive embedding tables with a parameter-efficient factorization. By breaking a macro-token into its constituent components (bytes) and combining them with their internal positions via the Kronecker product, we achieve robust and highly compressed representations.

To naturally extend this to **Images** and **Audio** without relying on heavy external encoders, we map raw structural signals (pixels and spectrograms) into an 8-bit (0-255) space. Furthermore, to capture the complex spatial dynamics of visual data, we introduce **learnable positional parameters** directly into the Kronecker geometry.

---

## 2. Preprocessing: Direct Modality Decomposition

We bypass external latent tokenizers and directly process the raw signals into a bounded 8-bit basis space.

### A. Text (The Baseline)
*   **Macro-Token:** A standard BPE subword.
*   **Micro-Sequence:** The sequence of UTF-8 bytes representing the subword (e.g., `[98, 121, 116, 101]`).
*   **Internal Position:** A 1D positional index for each byte within the subword.

### B. Image (Direct Patching with Learnable Positional Parameters)
*   **Macro-Token:** A 2D Image Patch (e.g., $16 \times 16$ pixels).
*   **Micro-Sequence:** Raw 8-bit RGB pixel intensities. Each color channel (R, G, B) natively maps to a discrete value between 0 and 255, acting as a universal structural byte.
*   **Internal Position & Learnable Parameters:** Instead of a purely deterministic grid, the spatial index $(x, y, c)$ representing the width, height, and color channel is backed by a **learnable positional embedding matrix**. This allows the model to fluidly learn the internal geometric structure, spatial biases, and color-channel relationships within the patch.
*   **Macro Position:** Additionally, a learnable macro-positional parameter is added to the final aggregated patch representation to encode where the $16 \times 16$ patch sits within the global image grid.

### C. Audio (Mel Spectrogram Patches)
*   **Macro-Token:** A temporal frame/slice of a Mel Spectrogram.
*   **Micro-Sequence:** The energy intensity of the spectrogram, quantized to an 8-bit resolution (0-255), transforming continuous audio frequencies into discrete structural bytes.
*   **Internal Position:** A 2D structural index $(t, f)$ where $t$ is the micro-time step and $f$ is the mel frequency bin within the macro-frame.

---

## 3. The Multimodal Kronecker Formulation

With modalities stripped to 8-bit values, they seamlessly share the same semantic foundation.

Let the universal byte basis matrix be $\mathcal{B}$ (size $256 \times d_{basis}$). 
Let $\mathcal{P}_{image}$ be the **learnable spatial positional basis matrix** for image coordinates $(x, y, c)$, and $\mathcal{P}_{text}, \mathcal{P}_{audio}$ be the structural bases for the other modalities.

For an image patch $T$ composed of $k$ sub-pixel bytes:

1.  **Extract Bases:** Retrieve the universal byte representation $v_i = \mathcal{B}[b_i]$.
2.  **Learnable Spatial Position:** Retrieve the learnable positional parameter for the specific $(x, y, c)$ coordinate, $u_i = \mathcal{P}_{image}[x, y, c]$.
3.  **Kronecker Product:** Multiply the byte and learnable position vectors to fuse intensity with spatial geometry:
    $$ \mathbf{K}_i = v_i \otimes u_i $$
4.  **Aggregation:** Sum the micro-representations across the entire patch:
    $$ \mathbf{E}_{raw} = \sum_{i=1}^{k} (v_i \otimes u_i) $$
5.  **Universal Projection & Macro-Positioning:** Pass the aggregated tensor through a learned projection matrix $W_{proj}$ and add the global learnable patch positional parameter $P_{global}$:
    $$ \Phi(T) = W_{proj} \mathbf{E}_{raw} + P_{global} $$

---

## 4. Advantages of Learnable Spatial Kronecker Embeddings

*   **Adaptive Receptive Fields:** By making the micro-positional parameters within the image patch learnable, the model is not forced to treat every spatial coordinate rigidly. It can learn to weigh central pixels differently than edge pixels within the Kronecker operation itself.
*   **Zero Encoder Latency:** We completely remove the latency of separate Vision Transformers or Audio Codecs.
*   **Universal 8-bit Symmetry:** Text, Images, and Audio organically share the exact same 256-value basis matrix, creating a unified semantic foundation at the absolute lowest data level.
