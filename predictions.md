## Predictions (before measuring)

- qjoule: 0.86 ms for both, 0.75 µJ float32, 0.31 µJ int4
- Mine: float32 2-4 ms, int4 1-3 ms
- Energy at an assumed 250 mW: float32 500-1,000 µJ, int4 250-750 µJ
- int4 uses about 1.5x less energy
- Why int4 is faster: reading 8x more weight data (~200 KB vs. ~25 KB) slows float32 down more than unpacking slows int4 down