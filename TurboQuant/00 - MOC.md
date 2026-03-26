# TurboQuant - Map of Content

Welcome to the TurboQuant knowledge vault. This is a comprehensive resource for understanding and implementing Google's breakthrough quantization algorithm.

## Quick Navigation

### Getting Started
1. [[01 - Core Concepts]] - What is TurboQuant and why it matters
2. [[02 - Algorithm Details]] - How the algorithm works (theorems, pseudocode)
3. [[03 - Implementations]] - Current implementation status

### Deep Dive
4. [[04 - Benchmarks]] - Performance results
5. [[05 - Use Cases]] - KV cache, vector search, model quantization
6. [[06 - Related Work]] - Product quantization, other methods

### Active Research
7. [[07 - Research Tracking]] - Implementation status, latest developments

## What is TurboQuant?

TurboQuant is a vector quantization algorithm that achieves:
- **6x+ memory reduction** for KV cache compression
- **8x speedup** in attention computation
- **Zero accuracy loss** with 3-bit quantization
- **Zero memory overhead** (no quantization constants)

## Key Innovations

1. **PolarQuant**: Two-stage compression using polar coordinates
2. **QJL**: 1-bit residual correction with Johnson-Lindenstrauss
3. **Zero Overhead**: No quantization constants needed
4. **Online**: Works without data-specific preprocessing

## Papers

All papers stored in `Papers/`:
- `turboquant-main.pdf` - Main algorithm (arXiv:2504.19874)
- `polarquant.pdf` - PolarQuant (arXiv:2502.02617)
- `qjl.pdf` - QJL foundation (arXiv:2406.03482)

## Implementation Status

| Project | Status | Priority |
|---------|--------|----------|
| llama.cpp | 🟡 In Progress | High |
| vLLM | ⚪ Planning | High |
| TensorRT-LLM | ⚪ Planning | Medium |
| PyTorch Native | ⚪ Not Started | Medium |

## Quick Commands

```bash
# Check implementation status
bun Skills/turboquant-learning/scripts/status.ts

# Research latest developments
bun Skills/turboquant-learning/scripts/research.ts --latest

# Track specific implementation
bun Skills/turboquant-learning/scripts/track.ts --repo llama.cpp
```

## External Resources

- **Official Website**: https://turboquant.net/
- **Google Research Blog**: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- **llama.cpp Branch**: https://github.com/mudler/llama.cpp/tree/feat/turbo-quant

## How to Use This Vault

1. **Start here** - Read [[01 - Core Concepts]]
2. **Understand details** - Read [[02 - Algorithm Details]]
3. **Track progress** - Check [[07 - Research Tracking]]
4. **Implement** - Follow implementation guides as they become available

## Contributing

This vault is maintained through the `turboquant-learning` skill. Run research commands to auto-update tracking information.

---

*Last updated: 2026-03-25*
*Created by: turboquant-learning skill*