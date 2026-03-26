# 01 - Core Concepts

## What is TurboQuant?

TurboQuant is a breakthrough **vector quantization** algorithm from Google Research that achieves extreme compression of high-dimensional vectors while preserving their geometric properties.

## Key Achievement

| Metric | Result |
|--------|--------|
| Memory Reduction | 6x+ |
| Speedup (H100) | 8x |
| Accuracy Loss | Zero |
| Bits per Coordinate | 3 bits |
| Overhead | Zero |

## The Problem: KV Cache Bottleneck

In transformer models, the **KV (key-value) cache** stores embeddings from previously generated tokens:
- Scales with model size (layers × attention heads)
- Scales with context length
- Becomes a major memory and compute bottleneck
- Limits context length on consumer hardware

Traditional quantization adds **overhead** (1-2 extra bits per number for quantization constants), partially defeating the purpose.

## The Solution: Two-Stage Compression

### Stage 1: PolarQuant
- Randomly rotate vectors → coordinates follow Beta distribution
- Apply optimal Lloyd-Max scalar quantizer per coordinate
- Uses polar coordinates (radius + angle)
- Captures main concept with most bits
- **Result**: High-quality compression, zero overhead

### Stage 2: QJL (1-bit correction)
- Apply Johnson-Lindenstrauss Transform to residual
- Reduce to 1-bit sign (+1/-1)
- Eliminates bias from MSE-optimized quantizer
- **Result**: Unbiased inner product estimation

## Why It Works

1. **Random Rotation**: Makes worst-case vectors behave like random points on sphere
2. **Beta Distribution**: Concentrated distribution easier to quantize
3. **Near-Independence**: In high dimensions, coordinates become nearly independent
4. **Optimal Scalar Quantization**: Can quantize each coordinate separately
5. **QJL Residual**: Removes bias with just 1 bit

## Use Cases

### 1. KV Cache Compression
- Run 32K+ context on phones/consumer GPUs
- Faster attention computation
- Lower inference costs

### 2. Vector Search
- Semantic search at scale
- Recommendation systems
- RAG (Retrieval-Augmented Generation)

### 3. Model Quantization
- Compress weights and activations
- Deploy larger models on smaller hardware

## Mathematical Foundation

### Distortion Metrics

**MSE (Mean Squared Error)**:
```
Dmse = E[||x - Q⁻¹(Q(x))||²₂]
```

**Inner Product Error**:
```
Dprod = E[|<y, x> - <y, Q⁻¹(Q(x))>|²]
```

### Lower Bounds (Theorem 3)

For any randomized quantizer Q:
- **MSE**: Dmse(Q) ≥ 1/4ᵇ
- **Inner Product**: Dprod(Q) ≥ ||y||²₂/d · 1/4ᵇ

### TurboQuant Achieves

- **MSE**: Within factor √3π/2 ≈ 2.7 of lower bound
- **Inner Product**: Unbiased estimator with near-optimal variance

## Related Concepts

- [[02 - Algorithm Details]]
- [[Vector Quantization]]
- [[Johnson-Lindenstrauss Transform]]
- [[Product Quantization]]
- [[KV Cache]]
- [[Attention Mechanism]]

## Tags

#turboquant #quantization #kv-cache #vector-quantization #llm-efficiency