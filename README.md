# XPv4 Sharpe

**Constrained Sharpe-ratio maximization over 1,048,576 portfolios** via
Dinkelbach fractional programming and the XPv4 page hierarchy.

Each portfolio is `K_t = [w_t[0..62], -sigma_t]` and the parametric query is
`Q(lambda) = [mu, lambda]`, so
`<Q(lambda), K_t> > r_f  <=>  Sharpe(w_t) > lambda`.
Maximizing the ratio becomes a short sequence of exact linear XPv4 queries.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 portfolios, B = 8 market regimes, 63 factors, rf = 0.02:

| metric | XPv4 | brute force FP32 |
|---|---:|---:|
| build | 194.05 ms | |
| query | **6.941 ms** min (45.1x) | 313.16 ms |
| iterations | 3 (Dinkelbach) | |
| chunks opened | 43,480 / 524,288 (8.29%) | 100% |
| exact optimum | **8/8** | reference |
| Sharpe[0] | 1.5639 | 1.5639 |

The author's 8-core run reported 78.2x and 13.78% chunks; here it is 45.1x and
8.29% on 2 cores. The certified optimum equals the brute-force optimum for all
8 queries, and the argmax id matches (19739).

## Honest limits

- Synthetic portfolios (clustered factor weights and volatilities), not real
  market data; this verifies the algorithm, not an investment claim.
- It takes 3 Dinkelbach iterations here (the loop caps at 12); one is not always
  enough, unlike ROCS.
- The warm start scans all pages once, so the build matters.
- Timing is 2-core and data-dependent.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_sharpe.c -o xp_sharpe -lm
./xp_sharpe
```

Exits 0 when all 8 Sharpe optima match brute force (they do).

## License

MIT.
