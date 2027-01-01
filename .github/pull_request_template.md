## Changes and validation

Describe the behavior change and how you verified it.

### For compiler and kernel optimizations

- [ ] Describe the optimization's preconditions and fallback.
- [ ] Compare against PyTorch and exercise the optimized and reference paths.
- [ ] Check singleton, empty, repeated and dynamic dimensions where applicable.
- [ ] Check aliases, shared weights and other consumers.
- [ ] Exercise exceptional numerical values and relevant Scratch VM behavior.
- [ ] Report timing, block count and project size changes.
- [ ] Review changed export snapshots after the correctness checks pass.
