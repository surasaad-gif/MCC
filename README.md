# F-MCC: Fractional Maximum Correntropy Criterion for robust adaptive filtering

Code accompanying the manuscript *A Novel Fractional Maximum Correntropy Criterion (F-MCC) Algorithm for
Robust Adaptive Filtering in Impulsive Noise Environments* (Circuits, Systems, and Signal Processing, CSSP-D-26-02158).

F-MCC update (Eq. (8) of the paper), with `g(n) = (|w(n)| + eps)^(1-alpha)` applied element-wise:

    w(n+1) = w(n) + eta * exp(-e(n)^2 / (2 sigma^2)) * e(n) * ( x(n) .* g(n) )

## Layout
- `matlab/` MATLAB/Octave scripts of the nominal-parameter experiments
  (`F_MCC_full_simulation.m`: Figures 2-5, Tables 3-6; `epsilon_sensitivity.m`: Table 1, Figure 1).
- `python/` NumPy code (vectorized over Monte Carlo trials) of the tuning, sparse-system, echo-cancellation and image studies.
- `data/` the two 512x512 grayscale test images (Lena, Baboon); the image code downsamples to 256x256.

## Installation
    python -m pip install -r requirements.txt     # Python 3.12 was used

## Reproducing the tables and figures (run inside `python/`; seeds are fixed in each script)
| Paper item | Command |
|---|---|
| Sanity check of the engine (Section 6.1 values) | `python rep.py` |
| Table 7 (equivalent step size) | `python theory_check.py` |
| Table 8 (dense system, tuned envelope) | `python run_dense.py` then `python run_gl.py` (adds GL-FMCC) |
| Table 9 (sparse system) | `python run_sparse.py` |
| PMCC / VSS-MCC rows of Tables 8-9 and 12 | `python run_extra.py old` (after `run_dense.py`, `run_gl.py`, `run_sparse.py`, `run_aec.py`) |
| Table 10 (L = 256, 512) | `python run_extra.py long_dense_256`, `long_sparse_256`, `long_dense_512`, `long_sparse_512` |
| Table 11 (alpha-stable and Laplace noise) | `python run_extra.py noise` |
| Sparsity sweep (Section 6.8) | `python sparsity_sweep.py` |
| Sparse epsilon sweep (Section 4.3) | `python eps_sparse.py` |
| Table 12 (echo cancellation) | `python run_aec.py` (writes `aec_env.pkl`) |
| Figure 6 | `python make_figs.py` after `run_dense.py`, `run_gl.py`, `run_sparse.py` |
| Figures 7 and 8 | `python make_figs_extra.py` (after `run_aec.py` and `images.py eval 10`) |
| Tables 13-14 (images) | `python images.py tune` then `python images.py eval 10` (the images must be in the working directory: `cp ../data/*.png .`) |

`iqa.py` implements PSNR, SSIM, MS-SSIM, FSIM, NIQE and BRISQUE (NIQE/BRISQUE via scikit-video and the `brisque` package,
with small compatibility patches for current NumPy/SciPy). NIQE/BRISQUE values can differ from MATLAB's `niqe`/`brisque`.

Tuning protocol (Section 5.1): parameters are chosen by grid search on data generated with one seed and evaluated on data
generated with another seed (`harness.tune_and_eval`).

## Citation
Please cite the paper when using this code. Licence: MIT.
