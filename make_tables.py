"""LaTeX snippets (Table I rows and Appendices A-D) and summary numbers from out/results.json (run 0)."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
R = json.load(open(os.path.join(OUT, "results.json")))
run0 = {(r["channel"], r["p"]): r for r in R if r["ensemble"] == "hs" and r["run"] == 0}
NAMES = {"bit_flip": "Bit flip", "phase_flip": "Phase flip", "bit_phase_flip": "Bit-phase flip",
         "amplitude_damping": "Amplitude damping"}
PAULI_TEX = ["I", r"\sigma_{1}", r"\sigma_{2}", r"\sigma_{3}"]


def cnum(z, nd=3, tol=None):
    """Format a complex number compactly for LaTeX (rounded to nd decimals)."""
    tol = tol if tol is not None else 0.5 * 10 ** (-nd)
    re, im = np.real(z), np.imag(z)
    re = 0.0 if abs(re) < tol else re
    im = 0.0 if abs(im) < tol else im
    fmt = f"{{:.{nd}f}}"
    if im == 0.0 and re == 0.0:
        return "0"
    if im == 0.0:
        return fmt.format(re)
    if re == 0.0:
        return fmt.format(im) + "i"
    sign = "+" if im > 0 else "-"
    return f"{fmt.format(re)}{sign}{fmt.format(abs(im))}i"


def chi_tex(r):
    chi = np.array(r["chi_real"]) + 1j * np.array(r["chi_imag"])
    rows = [" & ".join(cnum(chi[m, n]) for n in range(4)) for m in range(4)]
    return "\\begin{equation*}\n   \\chi = \n   \\begin{pmatrix}\n    " + "\\\\\n    ".join(rows) + "\n   \\end{pmatrix}.\n\\end{equation*}"


def kraus_tex(r):
    """Coefficients c_ij of E_i = sum_j c_ij E~_j, E~ = (I, s1, s2, s3), as an array (3 decimals)."""
    rows = []
    for i in range(4):
        c = np.array(r["kraus_coeffs_real"][i]) + 1j * np.array(r["kraus_coeffs_imag"][i])
        cells = [("0" if abs(c[j]) < 5e-4 else cnum(c[j])) for j in range(4)]
        rows.append(f"E_{{{i}}} & " + " & ".join(cells))
    return ("\\begin{equation*}\n   \\begin{array}{c|cccc}\n    & I & \\sigma_{1} & \\sigma_{2} & \\sigma_{3}\\\\ \\hline\n    "
            + "\\\\\n    ".join(rows) + "\n   \\end{array}\n\\end{equation*}")


def appendix(channel, label, title, sym):
    out = [f"\\section{{{title}}}\\label{{{label}}}"]
    for k, p in enumerate((0.01, 0.05)):
        r = run0[(channel, p)]
        intro = (f"Following this procedure for the {title.lower()} with ${sym}={p}$, we obtain the following chi matrix "
                 f"representing the map learned by the neural network" if (channel == "bit_flip" and k == 0)
                 else f"For the {title.lower()} with ${sym}={p}$, we get")
        out.append(intro)
        out.append(chi_tex(r))
        out.append("The coefficients $c_{ij}$ of the corresponding Kraus operators, $E_{i}=\\sum_{j}c_{ij}\\tilde{E}_{j}$, are"
                   if (channel == "bit_flip" and k == 0) else "The coefficients of the corresponding Kraus operators are")
        out.append(kraus_tex(r))
    return "\n".join(out)


if __name__ == "__main__":
    # ---------------- Table I
    rows = []
    for ch in ["bit_flip", "phase_flip", "bit_phase_flip", "amplitude_damping"]:
        for p in (0.01, 0.05):
            r = run0[(ch, p)]
            A = np.array(r["A"])
            rows.append(f"{NAMES[ch]} & {p:.2f} & {A[0,0]:.4f} & {A[1,1]:.4f} & {A[2,2]:.4f} & {min(r['chi_eigs']):.4f} & "
                        f"{r['Favg_channel']:.4f} & {r['Favg_with_map']:.4f} & {r['mstd_noisy']:.5f} & {r['mstd_rec']:.5f} \\\\")
    open(os.path.join(OUT, "table1_rows.tex"), "w").write("\n".join(rows) + "\n")
    # ---------------- Appendices A-D
    apps = [appendix("bit_flip", "appendix1", "Bit flip channel", "p"),
            appendix("phase_flip", "appendix2", "Phase flip channel", "p"),
            appendix("bit_phase_flip", "appendix3", "Bit-phase flip channel", "p"),
            appendix("amplitude_damping", "appendix4", "Amplitude damping channel", r"\gamma")]
    open(os.path.join(OUT, "appendices.tex"), "w").write("\n\n".join(apps) + "\n")
    # ---------------- summary numbers used in the text
    sel = [run0[(ch, p)] for ch in NAMES for p in (0.01, 0.05)]
    chis = [np.array(r["chi_real"]) + 1j * np.array(r["chi_imag"]) for r in sel]
    As = [np.array(r["A"]) for r in sel]
    summ = {
        "chi00_range": [min(c[0, 0].real for c in chis), max(c[0, 0].real for c in chis)],
        "chi_diag_other_range": [min(min(c[k, k].real for k in (1, 2, 3)) for c in chis),
                                 max(max(c[k, k].real for k in (1, 2, 3)) for c in chis)],
        "chi_offdiag_max_abs": max(np.abs(c - np.diag(np.diag(c))).max() for c in chis),
        "A_offdiag_max_abs": max(np.abs(A - np.diag(np.diag(A))).max() for A in As),
        "b_max_abs": max(np.abs(np.array(r["b"])).max() for r in sel),
        "c_range": [min(np.trace(A) / 3 for A in As), max(np.trace(A) / 3 for A in As)],
        "lambda_min_range": [min(min(r["chi_eigs"]) for r in sel), max(min(r["chi_eigs"]) for r in sel)],
        "kraus_delta_max": max(r["kraus_delta"] for r in R if min(r["chi_eigs"]) >= 0),
    }
    hs = [r for r in R if r["ensemble"] == "hs"]
    pure = [r for r in R if r["ensemble"] == "pure"]
    lam = np.array([min(r["chi_eigs"]) for r in hs])
    summ.update({
        "hs_runs": len(hs), "hs_nonCP_runs": int((lam < 0).sum()),
        "hs_nonCP_detail": [(r["channel"], r["p"], round(min(r["chi_eigs"]), 4)) for r in hs if min(r["chi_eigs"]) < 0],
        "hs_max_p_all_CP": max(p for p in sorted({r["p"] for r in hs}) if all(min(r["chi_eigs"]) >= 0 for r in hs if r["p"] == p)),
        "hs_c_range": [min(r["c_mean_contraction"] for r in hs), max(r["c_mean_contraction"] for r in hs)],
        "hs_c_mean": float(np.mean([r["c_mean_contraction"] for r in hs])),
        "hs_frac_improved_range": [min(r["frac_improved"] for r in hs), max(r["frac_improved"] for r in hs)],
        "hs_frac_improved_mean": float(np.mean([r["frac_improved"] for r in hs])),
        "hs_purity_rest_range": [min(r["purity_not_improved"] for r in hs), max(r["purity_not_improved"] for r in hs)],
        "hs_purity_rest_mean": float(np.mean([r["purity_not_improved"] for r in hs])),
        "hs_msmtd_reduction_range": [min(1 - r["msmtd_rec"] / r["msmtd_noisy"] for r in hs), max(1 - r["msmtd_rec"] / r["msmtd_noisy"] for r in hs)],
        "hs_final_loss_range": [min(r["final_train_loss"] for r in hs), max(r["final_train_loss"] for r in hs)],
        "hs_dF_range": [min(r["Favg_with_map"] - r["Favg_channel"] for r in hs), max(r["Favg_with_map"] - r["Favg_channel"] for r in hs)],
        "hs_mstd_ratio_range": [min(r["mstd_rec"] / r["mstd_noisy"] for r in hs), max(r["mstd_rec"] / r["mstd_noisy"] for r in hs)],
        "hs_LS_dev_max": max(r["max_dev_from_least_squares"] for r in hs),
        "pure_c_range": [min(r["c_mean_contraction"] for r in pure), max(r["c_mean_contraction"] for r in pure)],
        "pure_nonCP_runs": int(sum(min(r["chi_eigs"]) < 0 for r in pure)), "pure_runs": len(pure),
        "pure_lambda_min_range": [min(min(r["chi_eigs"]) for r in pure), max(min(r["chi_eigs"]) for r in pure)],
        "pure_dF_range": [min(r["Favg_with_map"] - r["Favg_channel"] for r in pure), max(r["Favg_with_map"] - r["Favg_channel"] for r in pure)],
        "pure_LS_dev_max": max(r["max_dev_from_least_squares"] for r in pure),
        "msmtd_noisy_p001_bitflip": run0[("bit_flip", 0.01)]["msmtd_noisy"],
        "msmtd_rec_p001_bitflip": run0[("bit_flip", 0.01)]["msmtd_rec"],
    })
    bf = run0[("bit_flip", 0.05)]; A = np.array(bf["A"])
    summ["bitflip_p005_A_diag"] = np.diag(A).tolist()
    summ["bitflip_p005_composite_diag"] = (np.diag(A) * np.array([1, 0.9, 0.9])).tolist()
    for ch in ["phase_flip", "bit_phase_flip"]:
        A2 = np.array(run0[(ch, 0.05)]["A"]); summ[ch + "_p005_A_diag"] = np.diag(A2).tolist()
    summ["bitflip_p001_F"] = [run0[("bit_flip", 0.01)]["Favg_channel"], run0[("bit_flip", 0.01)]["Favg_with_map"]]
    summ["bitflip_p001_mstd"] = [run0[("bit_flip", 0.01)]["mstd_noisy"], run0[("bit_flip", 0.01)]["mstd_rec"]]
    summ["bitflip_p005_mstd"] = [run0[("bit_flip", 0.05)]["mstd_noisy"], run0[("bit_flip", 0.05)]["mstd_rec"]]
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    for k, v in summ.items():
        print(k, v)
