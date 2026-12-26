# Density obstructions and a sharp rooted-completion barrier for planar universality

Zenodo: [doi:10.5281/zenodo.24730818](https://doi.org/10.5281/zenodo.24730818) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
This repository contains the LaTeX manuscript, vector figures, and standalone Python verification script (`verify.py`) establishing two self-contained obstruction results for spanning planar universality in $G(n,p)$:
1. **Exact planar $1$-density profile:** $D_\Delta = 1, 3/2, 2, 12/5, 30/11$ for $\Delta = 1, 2, 3, 4, 5$ (attained by $K_2, K_3, K_4$, the octahedron, and the icosahedron) and $D_\Delta = 3$ (unattained) for $\Delta \ge 6$, with an explicit degree-six capped cylinder family $T_k$ yielding the spanning necessary condition $p \ge (e^{1/3} - o(1)) n^{-1/3}$.
2. **Sharp rooted-completion barrier:** a Poisson limit for bad $F$-root copies in $X$ with no common neighbor in a fixed disjoint reservoir $U$ ($|U| \sim \rho |X|$) inside the critical window $m p^d = (d - e(F)/d)\log N + (e(F)/d)\log\log N + c$, giving a precise barrier to non-adaptive wheel-rim completion strategies.

## Contents
- `main.tex` / [`main.pdf`](main.pdf) — self-contained manuscript.
- `figures/density_witnesses.pdf`, `figures/rooted_window.pdf` — vector figures.
- `verify.py` — standalone reproducible verification script (`python verify.py`, seed `393171`, `rc=0`).
