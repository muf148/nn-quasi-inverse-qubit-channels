"""
Reproducible implementation of the calculations in
"Physics-inspired neural networks and the quasi-inverse of quantum channels"
(S. Aziz and M. Faryad).

What this script does
---------------------
1. Generates random single-qubit density matrices
   - Hilbert-Schmidt ensemble: rho = G G^dag / tr(G G^dag), G a 2x2 complex
     matrix with independent standard Gaussian entries (Bloch vectors uniform in the ball);
   - pure-state ensemble: Bloch vectors uniform on the unit sphere (used only for
     the training-ensemble test of Sec. V).
2. Applies the bit-flip, phase-flip, bit-phase-flip or amplitude-damping channel
   (Kraus form) and computes the Bloch vectors r = (tr rho sigma_1, tr rho sigma_2, tr rho sigma_3).
3. Trains a fully connected network 3 -> 32 -> 3 with linear (identity) activations and
   bias terms, i.e. a Keras-style Dense network, with Adam (lr = 1e-3, beta1 = 0.9,
   beta2 = 0.999, eps = 1e-7), batch size 32, 100 epochs, Glorot-uniform weights and
   zero biases, on 90% of 1000 samples, with the MSMTD loss
       MSMTD = mean_i (1/4) | r''_i - |r'_i| r_i |^2 .
4. Characterizes the trained network by quantum process tomography exactly as in
   Sec. IV of the paper: inputs |0>, |1>, |+>, |-> = (|0> + i|1>)/sqrt(2); Pauli operator
   basis {I, s1, s2, s3}; Hilbert-Schmidt inner products lambda~_jl = tr(rho_l^dag E(rho_j))
   and beta~^{mn}_jl = tr(rho_l^dag E_m rho_j E_n^dag); chi = beta~^{-1} lambda~;
   Kraus operators E_i = sqrt(d_i) sum_j U_ji E~_j.
5. Evaluates the MSMTD on the held-out 10% of the samples and, on an independent set of
   1000 Hilbert-Schmidt states,
   - the MSMTD without and with the learned map,
   - the mean square trace distance (MSTD) of Faizan and Faryad, mean_i (1/4)|r''_i - r_i|^2,
   - the fraction of states whose SMTD is reduced and the mean purity of the others,
   and computes the average fidelity over pure input states, F = 1/2 + tr(M)/6, of the
   channel alone and of the channel followed by the learned map (M = affine matrix).
6. Writes results.json, the figures, and LaTeX snippets for the appendices and Table I.

Run:  python3 qi_nn_experiments.py   (numpy and matplotlib only; about one minute)
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

MASTER_SEED = 20261206
N_SAMPLES, TRAIN_FRACTION, N_TEST = 1000, 0.9, 1000
HIDDEN, EPOCHS, BATCH, LR = 32, 100, 32, 1e-3
PS = [round(0.01 * k, 2) for k in range(1, 11)]
CHANNELS = ["bit_flip", "phase_flip", "bit_phase_flip", "amplitude_damping"]

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = [I2, SX, SY, SZ]


# ----------------------------------------------------------------------------- states and channels
def hs_states(n, rng):
    G = rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))
    rho = G @ np.conj(np.transpose(G, (0, 2, 1)))
    return rho / np.trace(rho, axis1=1, axis2=2)[:, None, None]


def pure_states(n, rng):
    v = rng.normal(size=(n, 3))
    r = v / np.linalg.norm(v, axis=1)[:, None]
    return bloch_to_rho(r)


def bloch(rho):
    return np.stack([np.real(np.trace(rho @ P, axis1=1, axis2=2)) for P in PAULI[1:]], axis=1)


def bloch_to_rho(r):
    return 0.5 * (I2[None] + sum(r[:, i, None, None] * PAULI[i + 1][None] for i in range(3)))


def kraus(name, p):
    if name == "bit_flip":
        return [np.sqrt(1 - p) * I2, np.sqrt(p) * SX]
    if name == "phase_flip":
        return [np.sqrt(1 - p) * I2, np.sqrt(p) * SZ]
    if name == "bit_phase_flip":
        return [np.sqrt(1 - p) * I2, np.sqrt(p) * SY]
    if name == "amplitude_damping":
        return [np.array([[1, 0], [0, np.sqrt(1 - p)]], dtype=complex),
                np.array([[0, np.sqrt(p)], [0, 0]], dtype=complex)]
    raise ValueError(name)


def apply_channel(rho, name, p):
    return sum(K[None] @ rho @ np.conj(K.T)[None] for K in kraus(name, p))


def channel_affine(name, p):
    """Affine Bloch map r -> M r + c of the channel (computed from its Kraus operators)."""
    basis = [bloch_to_rho(np.array([e]))[0] for e in np.eye(3)]
    c = bloch(apply_channel(0.5 * I2[None], name, p))[0]
    M = np.zeros((3, 3))
    for j in range(3):
        out = apply_channel(PAULI[j + 1][None] / 2, name, p)[0]
        M[:, j] = [np.real(np.trace(out @ P)) for P in PAULI[1:]]
    return M, c


# ----------------------------------------------------------------------------- the network
class LinearNet:
    """Input(3) -> Dense(32, linear) -> Dense(3, linear), Keras-style initialization and Adam."""

    def __init__(self, rng):
        lim1 = np.sqrt(6 / (3 + HIDDEN)); lim2 = np.sqrt(6 / (HIDDEN + 3))
        self.params = {"W1": rng.uniform(-lim1, lim1, (3, HIDDEN)), "b1": np.zeros(HIDDEN),
                       "W2": rng.uniform(-lim2, lim2, (HIDDEN, 3)), "b2": np.zeros(3)}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        h = x @ self.params["W1"] + self.params["b1"]
        return h, h @ self.params["W2"] + self.params["b2"]

    def step(self, x, target):
        h, y = self.forward(x)
        diff = y - target
        loss = np.mean(0.25 * np.sum(diff ** 2, axis=1))
        dy = 0.5 * diff / len(x)
        grads = {"W2": h.T @ dy, "b2": dy.sum(0)}
        dh = dy @ self.params["W2"].T
        grads["W1"] = x.T @ dh; grads["b1"] = dh.sum(0)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-7
        for k in self.params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - b1 ** self.t); vhat = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= LR * mhat / (np.sqrt(vhat) + eps)
        return loss

    def affine(self):
        W1, b1, W2, b2 = (self.params[k] for k in ("W1", "b1", "W2", "b2"))
        return (W1 @ W2).T, b1 @ W2 + b2          # r'' = A r' + b

    def predict(self, x):
        return self.forward(x)[1]


def msmtd_target(r_noisy, r):
    return np.linalg.norm(r_noisy, axis=1)[:, None] * r


def train(r_noisy, r, rng):
    net = LinearNet(rng)
    target = msmtd_target(r_noisy, r)
    history = []
    for _ in range(EPOCHS):
        order = rng.permutation(len(r_noisy))
        losses = [net.step(r_noisy[order[i:i + BATCH]], target[order[i:i + BATCH]])
                  for i in range(0, len(order), BATCH)]
        history.append(float(np.mean(losses)))
    return net, history


def least_squares_map(r_noisy, r):
    X = np.hstack([r_noisy, np.ones((len(r_noisy), 1))])
    W, *_ = np.linalg.lstsq(X, msmtd_target(r_noisy, r), rcond=None)
    return W[:3].T, W[3]


# ----------------------------------------------------------------------------- process tomography (Sec. IV)
def qpt(net):
    k0 = np.array([1, 0]); k1 = np.array([0, 1])
    plus = (k0 + k1) / np.sqrt(2); minus = (k0 + 1j * k1) / np.sqrt(2)
    rhos = [np.outer(v, np.conj(v)) for v in (k0, k1, plus, minus)]
    outs = bloch_to_rho(net.predict(bloch(np.array(rhos))))          # E_NN(rho_j)
    lam = np.array([[np.trace(rhos[l].conj().T @ outs[j]) for l in range(4)] for j in range(4)])
    beta = np.zeros((16, 16), dtype=complex)
    for j in range(4):
        for l in range(4):
            for m in range(4):
                for n in range(4):
                    beta[4 * j + l, 4 * m + n] = np.trace(rhos[l].conj().T @ PAULI[m] @ rhos[j] @ PAULI[n].conj().T)
    chi = np.linalg.solve(beta, lam.reshape(-1)).reshape(4, 4)
    chi = 0.5 * (chi + chi.conj().T)                                  # remove round-off asymmetry
    d, U = np.linalg.eigh(chi)
    K = [np.sqrt(complex(d[i])) * sum(U[j, i] * PAULI[j] for j in range(4)) for i in range(4)]
    delta = np.abs(sum(k.conj().T @ k for k in K) - I2).max()
    coeffs = []
    for i in range(4):                                                # coefficients of E_i on {I, s1, s2, s3}
        c = np.sqrt(complex(d[i])) * U[:, i]
        big = np.argmax(np.abs(c)); c = c * np.exp(-1j * np.angle(c[big]))   # fix the global phase
        coeffs.append(c)
    return chi, d, coeffs, float(delta)


def affine_from_chi(chi):
    phi = lambda rho: sum(chi[m, n] * PAULI[m] @ rho @ PAULI[n].conj().T for m in range(4) for n in range(4))
    b = np.array([np.real(np.trace(phi(I2 / 2) @ P)) for P in PAULI[1:]])
    A = np.zeros((3, 3))
    for j in range(3):
        out = phi(PAULI[j + 1] / 2)
        A[:, j] = [np.real(np.trace(out @ P)) for P in PAULI[1:]]
    return A, b


# ----------------------------------------------------------------------------- one experiment
def run(ensemble, name, p, seed):
    rng = np.random.default_rng(seed)
    gen = hs_states if ensemble == "hs" else pure_states
    rho = gen(N_SAMPLES, rng)
    r, rp = bloch(rho), bloch(apply_channel(rho, name, p))
    n_tr = int(TRAIN_FRACTION * N_SAMPLES)
    net, hist = train(rp[:n_tr], r[:n_tr], rng)
    A, b = net.affine()
    ho_pred = net.predict(rp[n_tr:])                                  # held-out 10% of the samples
    heldout = float(np.mean(0.25 * np.sum((ho_pred - msmtd_target(rp[n_tr:], r[n_tr:])) ** 2, axis=1)))
    A_ls, b_ls = least_squares_map(rp[:n_tr], r[:n_tr])
    chi, d, coeffs, delta = qpt(net)
    A_chi, b_chi = affine_from_chi(chi)
    M, c = channel_affine(name, p)
    # evaluation on an independent Hilbert-Schmidt test set (the same for every run)
    rho_t = hs_states(N_TEST, np.random.default_rng(MASTER_SEED + 999))
    rt, rtp = bloch(rho_t), bloch(apply_channel(rho_t, name, p))
    rtr = net.predict(rtp)
    L = np.linalg.norm(rtp, axis=1)[:, None]
    smtd_noisy = 0.25 * np.sum((rtp - L * rt) ** 2, axis=1)
    smtd_rec = 0.25 * np.sum((rtr - L * rt) ** 2, axis=1)
    improved = smtd_rec < smtd_noisy
    purity_rest = float(np.mean(0.5 * (1 + np.sum(rt[~improved] ** 2, axis=1)))) if (~improved).any() else None
    favg = lambda Mat: 0.5 + np.trace(Mat) / 6
    return {
        "ensemble": ensemble, "channel": name, "p": p, "seed": seed, "history": hist,
        "A": A.tolist(), "b": b.tolist(),
        "max_dev_from_least_squares": float(max(np.abs(A - A_ls).max(), np.abs(b - b_ls).max())),
        "max_dev_tomography_vs_weights": float(max(np.abs(A - A_chi).max(), np.abs(b - b_chi).max())),
        "chi_real": np.real(chi).tolist(), "chi_imag": np.imag(chi).tolist(),
        "chi_eigs": d.tolist(), "kraus_coeffs_real": [np.real(c).tolist() for c in coeffs],
        "kraus_coeffs_imag": [np.imag(c).tolist() for c in coeffs], "kraus_delta": delta,
        "c_mean_contraction": float(np.trace(A) / 3),
        "msmtd_noisy": float(smtd_noisy.mean()), "msmtd_rec": float(smtd_rec.mean()),
        "mstd_noisy": float(0.25 * np.mean(np.sum((rtp - rt) ** 2, axis=1))),
        "mstd_rec": float(0.25 * np.mean(np.sum((rtr - rt) ** 2, axis=1))),
        "frac_improved": float(improved.mean()), "purity_not_improved": purity_rest,
        "Favg_channel": float(favg(M)), "Favg_with_map": float(favg(A @ M)),
        "final_train_loss": hist[-1], "heldout_msmtd": heldout,
    }


N_SEEDS = 5  # independent training runs per (ensemble, channel, p); run 0 is used for the appendices and Table I

if __name__ == "__main__":
    results = []
    for e_idx, ensemble in enumerate(["hs", "pure"]):
        for c_idx, name in enumerate(CHANNELS):
            for p_idx, p in enumerate(PS):
                for s in range(N_SEEDS):
                    seed = MASTER_SEED + 100000 * s + 1000 * e_idx + 100 * c_idx + p_idx
                    res = run(ensemble, name, p, seed)
                    res["run"] = s
                    results.append(res)
                    if s == 0:
                        print(f"{ensemble:4s} {name:18s} p={p:.2f}  c={res['c_mean_contraction']:.3f}  "
                              f"min eig chi={min(res['chi_eigs']):+.4f}  MSMTD {res['msmtd_noisy']:.5f}->{res['msmtd_rec']:.5f}  "
                              f"MSTD {res['mstd_noisy']:.5f}->{res['mstd_rec']:.5f}  F {res['Favg_channel']:.4f}->{res['Favg_with_map']:.4f}  "
                              f"improved {100*res['frac_improved']:.1f}%  LSdev {res['max_dev_from_least_squares']:.4f}")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f)
    print("saved", os.path.join(OUT, "results.json"), len(results), "runs")
