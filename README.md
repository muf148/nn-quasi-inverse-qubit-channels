# nn-quasi-inverse-qubit-channels

Code for **"Physics-inspired neural networks and the quasi-inverse of quantum channels"**
by Sameen Aziz and Muhammad Faryad (Lahore University of Management Sciences).
An earlier version of the paper is on arXiv: [2506.11716](https://arxiv.org/abs/2506.11716).

A small feedforward network with linear activations is trained on the Bloch vectors of random
qubit states to undo the bit-flip, phase-flip, bit-phase-flip and amplitude-damping channels,
using the mean square of the modified trace distance (MSMTD) as the loss. Each trained network
is characterized by quantum process tomography (χ matrix and Kraus operators) and compared with
the quasi-inverse through the average fidelity and the mean square trace distance.

## Run

```
pip install -r requirements.txt
python qi_nn_experiments.py   # trains 400 networks and runs the tomography (about a minute)
python make_figures.py        # Figs. 3-5 of the paper
python make_tables.py         # Table I, Appendices A-D and the numbers quoted in the text
```

Everything is written to `out/`. The random seeds are fixed, so the results are reproducible
(tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11).

## What the scripts do

| Script | Output |
|---|---|
| `qi_nn_experiments.py` | `out/results.json`: for each training ensemble (Hilbert-Schmidt mixed states, pure states), channel, noise strength (0.01-0.10) and run (5 per case), the learned affine map, χ matrix, Kraus operators, MSMTD, mean square trace distance and average fidelity |
| `make_figures.py` | `out/fig3_training_loss`, `out/fig4_metrics`, `out/fig5_ensembles` (PDF and PNG) |
| `make_tables.py` | `out/table1_rows.tex`, `out/appendices.tex`, `out/summary.json` |

Network: input (3) → dense (32, linear) → dense (3, linear), with biases; Glorot-uniform
initialization; Adam with learning rate 1e-3; batch size 32; 100 epochs; 900 training states.

## Citation

```bibtex
@misc{aziz2025quasiinverse,
  author        = {Aziz, Sameen and Faryad, Muhammad},
  title         = {Physics-inspired neural networks and the quasi-inverse of quantum channels},
  year          = {2025},
  eprint        = {2506.11716},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

## License

MIT
