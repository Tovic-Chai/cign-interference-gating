# Interpreting Phase Dominance in Complex-Valued Graph Neural Networks via Interference Gating

Complex-valued neural networks are known to collapse when the phases of their trained weights are randomised but to keep working when the amplitudes are; this work asks why, from the viewpoint of graph topology. It proposes CIGN, a complex-valued graph network in which every message is weighted by the cosine of the phase difference between the two nodes (interference gating, no extra parameters), and reads phase as the skeleton of the learned connectivity, interference as a switch and amplitude as strength. On a synthetic signal/noise graph, fixing the weight amplitudes kept accuracy at 97.7%, while randomising the phases lowered it in every seed: to 43.8% in the paper's run and to 63.5% under a different random draw (see Results). On synthetic directed graphs (DSBM), CIGN had the highest mean accuracy when the flow strength was 0.75 or higher, and MagNet was better at the weakest flow (0.55).

## Paper

Jeongho Chai. *Interpreting Phase Dominance in Complex-Valued Graph Neural Networks via Interference Gating.* Korea Computer Congress 2026 (KCC 2026), Korean Institute of Information Scientists and Engineers (KIISE), undergraduate paper track, poster P7.8-05, Jeju, 26 June 2026. 3 pages.

The paper is written in Korean. This README is the English summary of the method, the code and the results.

## Results

Method in one line: a CIGN layer computes `h_i = modReLU( sum_j cos(theta_i - theta_j) * W z_j + W_self z_i )`, where `W` is complex and `theta_i` is one phase per node (angle of the sum of the node's complex features).

Settings used by both experiments: two CIGN layers with 32 complex hidden units, Adam (lr 0.01, weight decay 5e-4), 200 epochs, gate warmup `alpha(t) = min(1, (t+1)/50)`, phase-smoothness regulariser with weight 0.001, seeds 0-4. Baselines use the same optimiser without warmup or regulariser.

| experiment | command | number reported in the paper | number from a fresh run of this release |
|---|---|---|---|
| Lesion, original model (accuracy, mean of 5 seeds) | `python run_phase_amplitude_ablation.py` | 100% | 1.000 (CPU); 1.000 (`--device cuda`) |
| Lesion, amplitude destroyed, phase kept | same | 97.7% | 0.9775 (CPU); 0.9775 (`--device cuda`) |
| Lesion, phase destroyed, amplitude kept | same | 43.8% | 0.635 (CPU); 0.4375 (`--device cuda`) |
| DSBM, flow 0.55: GCN / GAT / RealCosGated / MagNet / CIGN (test accuracy, mean of 5 seeds) | `python run_dsbm_benchmark.py` | 0.283 / 0.273 / 0.340 / 0.387 / 0.303 | 0.283 / 0.273 / 0.347 / 0.353 / 0.323 |
| DSBM, flow 0.65, same order | same | 0.310 / 0.273 / 0.343 / 0.473 / 0.440 | 0.293 / 0.273 / 0.377 / 0.403 / 0.427 |
| DSBM, flow 0.75, same order | same | 0.307 / 0.273 / 0.407 / 0.657 / 0.730 | 0.323 / 0.273 / 0.387 / 0.633 / 0.673 |
| DSBM, flow 0.85, same order | same | 0.283 / 0.273 / 0.530 / 0.820 / 0.867 | 0.303 / 0.270 / 0.557 / 0.807 / 0.833 |
| DSBM, flow 0.95, same order | same | 0.277 / 0.273 / 0.690 / 0.917 / 0.960 | 0.337 / 0.273 / 0.663 / 0.897 / 0.977 |

Standard deviations and per-seed values are in `results/*.json` and `results/*.csv`.

![Phase vs. amplitude lesion on the signal/noise graph, fresh CPU run](results/phase_amplitude_ablation.png)

![DSBM benchmark over flow strength, fresh run](results/dsbm_benchmark.png)

Notes on the numbers:

- **Lesion experiment.** Graph: 80 target nodes, 2 classes, 8-dimensional features, 5 signal and 5 noise neighbours per target, signal strength 1.0. Accuracy is measured on the 80 labelled target nodes, which are also the training nodes; this experiment has no held-out split. If the trained model's training accuracy is below 0.7, it is retrained with seed + 100 (at most 3 attempts); this never triggered in the fresh runs. The amplitude lesion sets the magnitude of every entry of each complex weight matrix to that matrix's mean magnitude and keeps the phases; the phase lesion keeps the magnitudes and redraws the phases uniformly from [0, 2*pi). Biases and the real-valued classifier are not changed.
- **The phase-destroyed number depends on the random draw.** The phase lesion draws random phases from the generator of the device the model is on. With `--device cuda` the release reproduces the original per-seed values exactly (0.4125, 0.875, 0.3375, 0.2125, 0.35; mean 0.4375). On CPU the trained models give the same original and amplitude-destroyed values (1, 1, 0.9375, 1, 0.95 for amplitude destroyed), but the random phases differ and phase-destroyed accuracy is 0.625, 0.7625, 0.45, 0.4875, 0.85 (mean 0.635). On both devices phase-destroyed accuracy is below amplitude-destroyed accuracy for every seed, but its level varies widely (0.21 to 0.875 across seeds and devices). The paper's "43.8%, below chance" is the CUDA draw; the CPU draw does not fall below chance.
- **DSBM graphs differ from the paper's.** 300 nodes, 3 clusters, edge probability 0.3, 16-dimensional Gaussian features identical in distribution for all clusters, 60/20/20 split, test accuracy at the epoch with the best validation accuracy; MagNet uses K=1, q=0.25. In the original scripts the DSBM edges were drawn from Python's global `random` module (through networkx), which was never seeded, so the graphs behind the paper's table cannot be regenerated. This release seeds it, so the fresh run uses different graph samples from the same generator.
- **What holds and what does not in the fresh run.** CIGN has the highest mean accuracy at flow 0.75, 0.85 and 0.95, as in the paper. MagNet is higher than CIGN at flow 0.55, as in the paper, but at flow 0.65 CIGN is higher (0.427 vs 0.403), whereas the paper has MagNet higher (0.473 vs 0.440). Seed-to-seed standard deviations are large (CIGN: 0.12 to 0.15 at flow 0.65 to 0.85), so differences of a few points between CIGN and MagNet are within the spread.
- **GAT.** GAT's per-seed test accuracies are the same at every flow value in the original run (and at 4 of 5 flow values in the fresh run), with macro-F1 about 0.14. This is consistent with GAT predicting a single class on the symmetrised graph.
- **`results/original_run/`** holds, unchanged except for the file names, the result files of the original runs from which the paper's numbers were taken. The ablation file also contains a DSBM lesion run that the paper does not report (the base CIGN reached only 0.337 test accuracy there); that part is not included in this release.

## Setup

The fresh run used Python 3.10.6 on Windows with the exact package versions in `requirements.txt`. A CPU is enough; the default commands run on CPU. The original runs used a different software stack: the environment kept with the original code had Python 3.12 on Linux, torch 2.11.0, torch-geometric 2.7.0 and torch-geometric-signed-directed 1.0.1, and the original scripts selected a CUDA device when one was available.

```bash
python -m venv .venv
# activate the environment, then install the PyTorch 2.9.0 build for your platform, for example
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu     # CPU only
# or: pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8
pip install -r requirements.txt
```

MagNet and the DSBM generator come from the `torch-geometric-signed-directed` package (MIT licence), which is installed as a dependency. This repository contains no third-party code.

## Reproduce

Run from the repository root. Each script writes JSON, CSV and a figure to `results/` (overwriting the shipped files) and prints a summary.

```bash
# Section 4.2 / Figure 1: phase vs. amplitude lesion, 5 seeds (about 15 s on CPU)
python run_phase_amplitude_ablation.py

# Same experiment on a GPU; on our machine this reproduces the paper's per-seed values exactly
python run_phase_amplitude_ablation.py --device cuda --out-dir results/cuda

# Sections 4.3-4.4 / Table 1 / Figure 2: DSBM benchmark, 5 flow values x 5 seeds x 5 models (about 13 min on CPU)
python run_dsbm_benchmark.py

# A single flow value (about 2.5 min on CPU)
python run_dsbm_benchmark.py --flows 0.95
```

Options shared by both scripts: `--seeds`, `--epochs`, `--hidden`, `--device {cpu,cuda,auto}`, `--threads` (CPU threads, default 4; the graphs are tiny and more threads are slower), `--out-dir`. On CPU the results are deterministic and did not change with the thread count in our checks. On CUDA, MagNet is not deterministic (two identical runs gave different accuracies), and the benchmark ran about 2.5 times slower than on CPU.

## Repository layout

```
cign/
  complex_layers.py   ComplexLinear, modReLU, sum-then-atan2 node phase
  conv.py             CIGN layer (cos interference gate), RealCosGated layer, phase-smoothness regulariser
  models.py           CIGN and the baselines: GCN, GAT, RealCosGated, MagNet adapter
  lesion.py           amplitude / phase lesions of trained complex weights
  data.py             signal/noise graph and DSBM graph generators
  train.py            training loop, seeding, accuracy
run_phase_amplitude_ablation.py   entry point for Section 4.2 / Figure 1
run_dsbm_benchmark.py             entry point for Sections 4.3-4.4 / Table 1 / Figure 2
results/
  phase_amplitude_ablation.{json,csv,png}   fresh run, CPU
  cuda/phase_amplitude_ablation.{json,csv}  fresh run, --device cuda (figure not shipped)
  dsbm_benchmark.{json,csv,png}             fresh run, CPU
  original_run/                             per-seed results of the original runs behind the paper's numbers
requirements.txt
```

## Limitations

- Synthetic data only: the signal/noise graph and DSBM graphs. No real-world graph was tested.
- The lesion experiment has no held-out split: its accuracy is measured on the training nodes.
- The phase-destroyed accuracy depends strongly on the random phases drawn (0.21 to 0.875 across seeds and devices). Only its ordering against the amplitude lesion was stable; the paper's "below chance" level was not.
- No significance tests: results are means and standard deviations over 5 seeds, without confidence intervals or hypothesis tests.
- No per-component ablation: the separate contributions of the interference gate, the gate warmup, the phase-smoothness regulariser and the sum-then-atan2 node phase were not measured.

## Citation

```bibtex
@inproceedings{chai2026cign,
  author    = {Chai, Jeongho},
  title     = {Interpreting Phase Dominance in Complex-Valued Graph Neural Networks via Interference Gating},
  booktitle = {Korea Computer Congress 2026 (KCC 2026)},
  publisher = {Korean Institute of Information Scientists and Engineers (KIISE)},
  address   = {Jeju, Korea},
  month     = jun,
  year      = {2026},
  note      = {Undergraduate paper track, poster P7.8-05. In Korean.}
}
```

## License

MIT. See `LICENSE`.
