# 02 - Algorithm Details

## TurboQuant Algorithm

### Pseudocode

```python
# Stage 1: PolarQuant (MSE optimization)
Π = random_rotation_matrix(d)  # Precomputed
y = Π · x  # Rotate input vector

# Quantize each coordinate using Lloyd-Max quantizer
for j in range(d):
    idx[j] = argmin_k |y[j] - c[k]|  # c = centroids

# Stage 2: QJL residual correction (for inner products)
residual = y - reconstruct(idx, c)
qjl_bits = sign(S · residual)  # 1-bit quantization

# Dequantization
y_hat = reconstruct(idx, c) + QJL_dequant(qjl_bits)
x_hat = Πᵀ · y_hat  # Rotate back
```

## Algorithm 1: TurboQuant_mse (MSE Optimized)

**Input**: Dimension d, bit-width b, vector x ∈ S^(d-1)

**Global Parameters**:
1. Generate random rotation matrix Π ∈ R^(d×d)
2. Precompute centroids c₁, c₂, ..., c_(2^b) minimizing MSE

**Quantization**:
```
1. y ← Π · x
2. For each coordinate j ∈ [d]:
   idxⱼ ← argminₖ |yⱼ - cₖ|
3. Output: idx (b-bit integers)
```

**Dequantization**:
```
1. For each j: ỹⱼ ← c_{idxⱼ}
2. x̃ ← Πᵀ · ỹ
3. Output: x̃ (reconstructed vector)
```

## Algorithm 2: TurboQuant_prod (Inner Product Optimized)

Two-stage approach:

**Stage 1**: Apply TurboQuant_mse with bit-width (b-1)
- Uses b-1 bits for main compression
- Leaves residual error

**Stage 2**: Apply QJL to residual
- Uses 1 bit for residual correction
- Total: b bits

## Key Theorems

### Theorem 1: MSE Performance

For any bit-width b ≥ 1:
```
Dmse ≤ √(3π/2) · 1/4ᵇ
```

Specific values:
| b | Dmse |
|---|------|
| 1 | 0.36 |
| 2 | 0.117 |
| 3 | 0.03 |
| 4 | 0.009 |

### Theorem 2: Inner Product Performance

For any bit-width b ≥ 1:
```
Dprod ≤ √(3π²) · ||y||²₂/d · 1/4ᵇ

E[<y, Q⁻¹(Q(x))>] = <y, x>  (unbiased)
```

Specific values:
| b | Dprod (normalized by d) |
|---|------------------------|
| 1 | 1.57/d |
| 2 | 0.56/d |
| 3 | 0.18/d |
| 4 | 0.047/d |

### Theorem 3: Lower Bounds (Information-Theoretic)

For ANY randomized quantizer Q:
```
Dmse(Q) ≥ 1/4ᵇ
Dprod(Q) ≥ ||y||²₂/d · 1/4ᵇ
```

**Result**: TurboQuant is within factor ~2.7 of theoretical optimum.

## Centroid Calculation (Lloyd-Max)

For Beta distribution f_X(x) = Γ(d/2)/(√π · Γ((d-1)/2)) · (1-x²)^((d-3)/2):

Solve continuous k-means:
```
C(f_X, b) = min_{c} Σᵢ ∫ |x - cᵢ|² · f_X(x) dx
```

For d → ∞ (Gaussian approximation):
- b=1: c = ±√(2/π) · 1/√d
- b=2: c = ±0.453/√d, ±1.51/√d

## Practical Implementation Notes

### Precomputation
1. Generate random rotation matrix once (QR decomposition)
2. Precompute Lloyd-Max centroids for b=1,2,3,4
3. Store in lookup tables

### Runtime
- Rotation: O(d²) or O(d log d) with FFT
- Quantization: O(d) with table lookup
- Dequantization: O(d)

### Memory Layout
```
Quantized format:
- Indices: b·d bits
- Norm: 32 bits (optional, for rescaling)
- Total: b·d + 32 bits
```

## Comparison with Baselines

| Method | Type | Overhead | Speed | Quality |
|--------|------|----------|-------|---------|
| KIVI | Online | Yes | Fast | Good |
| PQ | Offline | High | Slow | Best |
| Grid-based | Online | No | Slow | Good |
| **TurboQuant** | **Online** | **No** | **Fast** | **Near-optimal** |

## JAX Implementation Sketch

```python
import jax
import jax.numpy as jnp

def turboquant_mse(x, rotation_matrix, centroids, b):
    """TurboQuant MSE-optimized quantization."""
    # Rotate
    y = rotation_matrix @ x
    
    # Quantize each coordinate
    distances = jnp.abs(y[:, None] - centroids[None, :])
    indices = jnp.argmin(distances, axis=1)
    
    return indices

def turboquant_dequant(indices, rotation_matrix, centroids):
    """Dequantize."""
    # Reconstruct
    y_recon = centroids[indices]
    
    # Rotate back
    x_recon = rotation_matrix.T @ y_recon
    
    return x_recon
```

## References

- Paper: TurboQuant (arXiv:2504.19874)
- Paper: PolarQuant (arXiv:2502.02617)
- Paper: QJL (arXiv:2406.03482)

## Tags

#algorithm #implementation #theory #optimization