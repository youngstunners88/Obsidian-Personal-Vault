# TurboQuant Knowledge Vault

A comprehensive knowledge base for Google's TurboQuant compression algorithm and related quantization techniques.

## Overview

TurboQuant is a breakthrough compression algorithm from Google Research that achieves:
- **6x+ memory reduction** for KV cache compression
- **Up to 8x speedup** in attention computation
- **Zero accuracy loss** with 3-bit quantization
- **Zero memory overhead** (no quantization constants)

## Core Algorithms

### 1. TurboQuant (Main Algorithm)
- **Paper**: arXiv:2504.19874
- **Conference**: ICLR 2026
- **Purpose**: Two-stage compression combining PolarQuant + QJL

### 2. PolarQuant
- **Paper**: arXiv:2502.02617
- **Conference**: AISTATS 2026
- **Purpose**: High-quality compression using polar coordinate transformation

### 3. QJL (Quantized Johnson-Lindenstrauss)
- **Paper**: arXiv:2406.03482
- **Purpose**: 1-bit residual correction with zero overhead

## How It Works

### Stage 1: PolarQuant Compression
```
1. Randomly rotate data vectors
2. Apply standard quantizer to each coordinate
3. Uses most bits to capture main concept
4. Convert to polar coordinates (radius + angle)
```

### Stage 2: QJL Residual Correction
```
1. Apply Johnson-Lindenstrauss Transform
2. Reduce to 1-bit sign (+1/-1)
3. Zero memory overhead
4. Eliminates quantization bias
```

## Key Innovations

1. **Polar Coordinate Transformation**: Eliminates normalization overhead
2. **1-bit Residual**: QJL removes bias with just 1 bit per number
3. **Zero Overhead**: No quantization constants to store
4. **Data-Oblivious**: Works without dataset-specific tuning

## Use Cases

### KV Cache Compression
- 3-bit KV cache compression feasible on consumer hardware
- 32K+ context possible on phones
- Faster attention computation (8x speedup)

### Vector Search
- High-dimensional nearest neighbor search
- Semantic search at scale
- Recommendation systems

## Benchmarks

| Benchmark | Metric | Result |
|-----------|--------|--------|
| LongBench | Accuracy | Near-lossless |
| Needle in Haystack | Recall | Perfect |
| H100 GPU | Speedup | 8x at 4-bit |
| Memory | Reduction | 6x+ |

## Implementations

| Project | Status | Link |
|---------|--------|------|
| llama.cpp | In Progress | github.com/ggml-org/llama.cpp |
| PyTorch | Research | N/A |
| JAX | Official | Google Research |

## Resources

- [Official Blog Post](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- [TurboQuant Website](https://turboquant.net/)
- Papers in `Papers/` directory

## MOC (Map of Content)

- [[01 - Core Concepts]]
- [[02 - Algorithm Details]]
- [[03 - Implementations]]
- [[04 - Benchmarks]]
- [[05 - Use Cases]]
- [[06 - Related Work]]
- [[07 - Research Tracking]]

## Tags

#quantization #kv-cache #compression #llm-efficiency #google-research #turboquant #polarquant #qjl #vector-search