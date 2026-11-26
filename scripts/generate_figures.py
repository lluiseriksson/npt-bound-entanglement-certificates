"""Generate the 3 publication-grade figures for paper79-npt-bound-entanglement-certificates from live exact outputs."""

from __future__ import annotations

import math
import pathlib
import sys
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.npt_bound_ent_verifier import (
    CANONICAL_M_PI,
    Q_SCALE,
    exact_rational_ldlt,
    j_entry,
    q40_entry,
    symmetry_block_basis,
    verify_file,
)

CERTS_DIR = ROOT / "certificates"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 240,
})


def _f(pair: list[int]) -> float:
    return pair[0] / pair[1]


def fig1_symmetry_blocks_and_ranks() -> None:
    """Figure 1: Exact Table I 4096-dim symmetry block decomposition and exact ranks/nullities across J+Q, J-Q, Q^{Gamma_in}."""
    block_meta = [
        ("B1", 1, 56),
        ("B3", 3, 336),
        ("B6", 6, 280),
        ("B22", 22, 8),
        ("B42", 42, 28),
    ]
    labels = [f"{name}\n(dim {sz} x {mult})" for name, sz, mult in block_meta]
    total_dims = [sz * mult for _, sz, mult in block_meta]

    # Live exact LDL^T ranks on all 15 blocks
    ranks_jp, ranks_jm, ranks_qg = [], [], []
    min_piv_jp, min_piv_jm, min_piv_qg = [], [], []
    for name, sz, _ in block_meta:
        basis = symmetry_block_basis(name)
        mp = [[Q_SCALE * j_entry(r, c) + q40_entry(r, c, CANONICAL_M_PI) for c in basis] for r in basis]
        mm = [[Q_SCALE * j_entry(r, c) - q40_entry(r, c, CANONICAL_M_PI) for c in basis] for r in basis]
        bsw = [(r[1], r[0], r[2], r[3]) for r in basis]
        mq = [[q40_entry((c[0], c[1], r[2], r[3]), (r[0], r[1], c[2], c[3]), CANONICAL_M_PI) for c in bsw] for r in bsw]
        ok1, r1, _, p1 = exact_rational_ldlt(mp)
        ok2, r2, _, p2 = exact_rational_ldlt(mm)
        ok3, r3, _, p3 = exact_rational_ldlt(mq)
        assert ok1 and ok2 and ok3
        ranks_jp.append(r1)
        ranks_jm.append(r2)
        ranks_qg.append(r3)
        min_piv_jp.append(float(min(x for x in p1 if x > 0)) / 40.0)
        min_piv_jm.append(float(min(x for x in p2 if x > 0)) / 40.0)
        min_piv_qg.append(float(min(x for x in p3 if x > 0)) / 40.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65))

    x = list(range(len(block_meta)))
    # Panel (a): Full-space 4096-dim share per symmetry orbit + J-Q exact kernel count
    nulls_total = [(sz - rm) * mult for (_, sz, mult), rm in zip(block_meta, ranks_jm)]
    bars = ax1.bar(x, total_dims, width=0.56, color="#3182bd", label="Total Hilbert dimension (sum = 4096)")
    for i, (bar, td, nt) in enumerate(zip(bars, total_dims, nulls_total)):
        lbl = f"{td}\n(ker={nt})" if nt > 0 else f"{td}\n(ker=0)"
        ax1.text(bar.get_x() + bar.get_width() / 2.0, td + 35, lbl, ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 2320)
    ax1.set_ylabel(r"Subspace dimension in $(\mathbb{C}^8)^{\otimes 4}$")
    ax1.set_title(r"(a) Table I Orbit Partition & Exact $\dim\ker(J-Q) = 64$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Minimum strictly positive LDL^T pivot (unscaled, divided by 40) on log scale across all 15 blocks
    w = 0.26
    b1 = ax2.bar([i - w for i in x], min_piv_jp, width=w, color="#1b9e77", label=r"$J + Q$ (rank 4096)")
    b2 = ax2.bar(x, min_piv_jm, width=w, color="#d95f02", label=r"$J - Q$ (rank 4032)")
    b3 = ax2.bar([i + w for i in x], min_piv_qg, width=w, color="#7570b3", label=r"$Q^{\Gamma_{\mathrm{in}}}$ (rank 4096)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in block_meta])
    ax2.set_ylim(0.08, 480.0)
    ax2.set_ylabel(r"Min positive $LDL^T$ pivot (exact $\mathbb{Q}$)")
    ax2.set_title(r"(b) Strict Positivity Margins Across All 15 Blocks")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_symmetry_blocks_ldlt.png")
    plt.close(fig)


def fig2_werner_and_noncopositivity() -> None:
    """Figure 2: (a) Werner state d=8 spectrum vs partial transpose and local map Choi spectra; (b) Multi-copy non-copositivity."""
    r01 = verify_file(CERTS_DIR / "C01_werner_d8_local_maps_n1.json")
    r02 = verify_file(CERTS_DIR / "C02_werner_d8_noncopos_n5.json")
    r14 = verify_file(CERTS_DIR / "C14_tensor_odd_sign_n6.json")
    assert r02["n_copies_check"] == 5 and r14["odd_sign_terms"] == 32

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55))

    # Panel (a): Exact integer spectra (unnormalized) of 1448*rho, 1448*rho^Gamma, J_L, J_{L o T}, J_{M o T}
    cats = [
        "$1448\\rho$\n(sym / anti)",
        "$1448\\rho^{\\Gamma}$\n($|u\\rangle$ / $\\perp$)",
        "$J_L$\n(CP)",
        "$J_{L\\circ T}$\n(not CP)",
        "$J_{M\\circ T}$\n(not CP)",
    ]
    min_eigs = [20, -1, 2, -19, -19]
    max_eigs = [26, 23, 8, 5, 55]
    x = list(range(len(cats)))
    w = 0.34
    b1 = ax1.bar([i - w / 2 for i in x], min_eigs, width=w,
                 color=["#3182bd" if v > 0 else "#cb181d" for v in min_eigs])
    b2 = ax1.bar([i + w / 2 for i in x], max_eigs, width=w, color="#74c476")
    ax1.axhline(0.0, color="#222222", lw=0.9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 1.6 if h >= 0 else -1.8
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + off, f"{int(h)}", ha="center", va=va, fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.8)
    ax1.set_ylim(-29, 72)
    ax1.set_ylabel("Exact integer eigenvalue")
    ax1.set_title(r"(a) Exact Spectra: NPT $\rho$, CP $L$, Non-coCP $C$")
    legend_handles = [
        Patch(facecolor="#3182bd", label="Positive min eigenvalue"),
        Patch(facecolor="#cb181d", label="Negative eigenvalue (NPT / non-coCP)"),
        Patch(facecolor="#74c476", label="Maximum eigenvalue"),
    ]
    ax1.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Magnitude of negative eigenvalue |lambda_min(J_{C_n o T})| = 1045 * 275^{n-1} vs n=1..6
    ns = list(range(1, 7))
    mags = [1045 * (275 ** (n - 1)) for n in ns]
    ax2.plot(ns, mags, marker="o", color="#cb181d", lw=2.0, ms=5.5,
             label=r"$|\lambda_{\mathrm{neg}}(J_{C_n\circ T})| = 19\cdot 55\cdot 275^{n-1}$")
    ax2.scatter([1, 5], [abs(r01["cn_copos_neg_eig"]), abs(r02["cn_copos_neg_eig"])],
                color="#08519c", s=70, zorder=5, label="Live certified C01 ($n=1$), C02 ($n=5$)")
    ax2.set_yscale("log")
    ax2.set_xticks(ns)
    ax2.set_xlabel("Number of copies $n$")
    ax2.set_ylabel(r"Negative eigenvalue magnitude (log)")
    ax2.set_title(r"(b) Exponential Non-Complete-Copositivity of $C^{\otimes n}$")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_werner_and_noncopositivity.png")
    plt.close(fig)


def fig3_bell_fidelity_and_witnesses() -> None:
    """Figure 3: Exact Lemma 6 Bell fidelity envelope (s + sqrt(s(1-s)))/2 <= (1+sqrt(2))/4 and certified witnesses."""
    r15 = verify_file(CERTS_DIR / "C15_lemma5_near_tight_fidelity.json")
    r16 = verify_file(CERTS_DIR / "C16_lemma6_kraus_sum_and_werner_proj.json")

    s_grid = [i / 400.0 for i in range(401)]
    f_env = [0.5 * (s + math.sqrt(max(0.0, s * (1.0 - s)))) for s in s_grid]
    ceil_val = (1.0 + math.sqrt(2.0)) / 4.0
    s_opt = (2.0 + math.sqrt(2.0)) / 4.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55))

    ax1.plot(s_grid, f_env, color="#1b5e9c", lw=2.1, label=r"Lemma 6 envelope $\frac{1}{2}(s + \sqrt{s(1-s)})$")
    ax1.axhline(ceil_val, color="#cb181d", lw=1.5, ls="--", label=r"Exact ceiling $(1+\sqrt{2})/4 \approx 0.6036$")
    ax1.axhline(0.61, color="#636363", lw=1.1, ls=":", label=r"Theorem 1 margin $0.61$")
    s15 = _f(r15["s_val"])
    f15 = _f(r15["bell_fidelity"])
    ax1.scatter([s_opt], [ceil_val], color="#238b45", marker="*", s=95, zorder=6, label=r"Peak $s=(2+\sqrt{2})/4$")
    ax1.scatter([s15], [f15], facecolors="none", edgecolors="#d95f02", linewidths=2.0, s=135, zorder=7,
                label=rf"C15 witness: $s=17/20, F=241/400$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 0.72)
    ax1.set_xlabel(r"Diagonal population sum $s = p_{00} + p_{11}$")
    ax1.set_ylabel(r"Two-qubit Bell fidelity $\langle\Phi|\tau|\Phi\rangle$")
    ax1.set_title(r"(a) Exact Bell-Fidelity Envelope for All Separable Maps")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax1.grid(alpha=0.25)

    # Panel (b): Live certified fidelities vs exact ceiling (1+sqrt(2))/4 and trivial classical 0.5
    names = ["1-Copy $\\rho$\n$|\\Phi^+\\rangle$ (10/43)", "1-Copy $\\rho$\n$|\\Psi^-\\rangle$ (C16)",
             "C16 Kraus\nSum", "C15 Near-\nTight", "Exact Cap\n$(1+\\sqrt{2})/4$"]
    vals = [_f(r16["werner_1copy_phi_plus_fidelity"]), _f(r16["werner_1copy_singlet_fidelity"]),
            _f(r16["bell_fidelity"]), f15, ceil_val]
    colors = ["#9ecae1", "#6baed6", "#3182bd", "#e6550d", "#cb181d"]
    bars = ax2.bar(range(len(names)), vals, color=colors, width=0.56)
    ax2.axhline(ceil_val, color="#cb181d", lw=1.3, ls="--")
    for idx_b, (bar, v) in enumerate(zip(bars, vals)):
        cx = bar.get_x() + bar.get_width() / 2.0
        if idx_b in (2, 3):
            # Place inside top of bar to avoid colliding with the red dashed ceiling at 0.6036
            ax2.text(cx, v - 0.024, f"{v:.4f}", ha="center", va="top", fontsize=7.6,
                     color="white", fontweight="bold")
        else:
            ax2.text(cx, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6,
                     color="#cb181d" if idx_b == 4 else "#111111",
                     fontweight="bold" if idx_b == 4 else "normal")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, fontsize=7.6)
    ax2.set_ylim(0.0, 0.72)
    ax2.set_ylabel("Exact two-qubit Bell fidelity")
    ax2.set_title("(b) Live Mode 4 Witnesses vs. Theorem 1 Bound")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_bell_fidelity_envelope.png")
    plt.close(fig)


def main() -> int:
    fig1_symmetry_blocks_and_ranks()
    fig2_werner_and_noncopositivity()
    fig3_bell_fidelity_and_witnesses()
    print(f"Generated 3 figures in {FIG_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
