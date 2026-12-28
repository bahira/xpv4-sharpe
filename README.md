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

## Multi-Regime Correlated Covariance Mode (`xp_sharpe_cov.c`)

`xp_sharpe.c` indexes a static scalar volatility `-sigma_t`. **`xp_sharpe_cov.c`** (pure C99, zero external deps, MIT) indexes raw portfolio weights ONCE and answers arbitrary rank-`r` correlated market covariance regimes $\Sigma_k = M_k^\top M_k$ with **zero index rebuild**, using the joint spectral-norm lower bound $\|M_k w\|_2^2 \ge \max(0, \|M_k \mu\|_2 - \sigma_{\max}(M_k) R)^2$ (`DISK_SVD`, Jacobi SVD on $r \times r$ Gram; formally verified in [`xeno-algebraic-jewels/proofs/XenoAlgebraicJewels.lean`](https://github.com/bahira/xeno-algebraic-jewels/blob/main/proofs/XenoAlgebraicJewels.lean)).

Measured on WSL Ubuntu `gcc 13.3 -O3 -march=native -Wall -Wextra -Werror` (`N = 65,536`, `D = 32`, `BS = 64`, `rank = 8`, single index build = **`8.21 ms`**, `0` rebuilds across 4 regimes):

| Regime | BF (ms) | `SEP_BALL` (ms / blks) | `DISK_SVD` (ms / blks) | vs BF | vs `SEP_BALL` | Ratio | vs Naive | Exact? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 14.85 | 2.94 (`170/3072`) | **1.28** (`55/3072`) | **11.60×** | **2.30×** | 42.67 | 7.67× | YES |
| 1 | 15.10 | 9.42 (`627/3072`) | **2.71** (`152/3072`) | **5.57×** | **3.48×** | 112.37 | 11.34× | YES |
| 2 | 15.37 | 5.96 (`382/3072`) | **2.21** (`120/3072`) | **6.95×** | **2.70×** | 28.68 | 4.27× | YES |
| 3 | 15.34 | 5.66 (`354/2048`) | **1.74** (`93/2048`) | **8.82×** | **3.25×** | 19.32 | 4.66× | YES |

```bash
make xp_sharpe_cov && ./xp_sharpe_cov
```

*(Also ASAN/UBSAN clean: `4/4 regimes exact == brute force`.)*

### Real Market Benchmark (Yahoo Finance, 32 Assets)

Evaluated on 500 aligned daily sessions (`2024-12-27 .. 2026-12-24`) across `32,768` clustered portfolios (`0` index rebuilds, `3.65 ms` build, rank-8 SVD explains `88.8–94.2%` variance, `4/4` regimes exact) in [`xeno-algebraic-jewels/bench/real_datasets/`](https://github.com/bahira/xeno-algebraic-jewels/tree/main/bench/real_datasets): `DISK_SVD` averages **`11.04×` vs brute force** (R0 `20.66×`, R2 `17.86×`, R3 honest boundary `0.97×`). Out-of-sample 30-day Sharpe confirms classic estimation-noise overfitting on unshrunk 90-day `μ̂` (`DISK_SVD −0.091` vs `Naive +0.217` vs `1/N +0.419`).

## License

MIT.
