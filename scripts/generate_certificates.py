"""Generate all 16 canonical JSON certificates (C01..C16) for NPT-BOUND-ENT-CERT-1.0."""

from __future__ import annotations

import json
import pathlib
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.npt_bound_ent_verifier import CANONICAL_M_PI, SCHEMA_VERSION, verify_file

CERTS_DIR = ROOT / "certificates"
CERTS_DIR.mkdir(parents=True, exist_ok=True)


def _r(num: int, den: int = 1) -> list[int]:
    f = Fraction(num, den)
    return [f.numerator, f.denominator]


def _write(filename: str, cert_id: str, mode: str, payload: dict) -> pathlib.Path:
    doc = {
        "schema_version": SCHEMA_VERSION,
        "cert_id": cert_id,
        "mode": mode,
        "payload": payload,
    }
    out = CERTS_DIR / filename
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    m_list = list(CANONICAL_M_PI)
    written: list[pathlib.Path] = []

    # C01: Mode 1 — Canonical d=8 Werner state rho=(23I-3SWAP)/1448, L, M, explicit matrix check, n=1 non-copositivity
    written.append(_write(
        "C01_werner_d8_local_maps_n1.json",
        "C01",
        "werner_and_local_maps",
        {
            "local_dim": 8,
            "werner_alpha": 23,
            "werner_beta": 3,
            "werner_denom": 1448,
            "verify_explicit_matrix": True,
            "l_tr": 5,
            "l_t": 3,
            "m_tr": 18,
            "m_id": 37,
            "scale_gamma": 37,
            "n_copies_check": 1,
        },
    ))

    # C02: Mode 1 — Multi-copy non-complete-copositivity check at n=5 copies
    written.append(_write(
        "C02_werner_d8_noncopos_n5.json",
        "C02",
        "werner_and_local_maps",
        {
            "local_dim": 8,
            "werner_alpha": 23,
            "werner_beta": 3,
            "werner_denom": 1448,
            "verify_explicit_matrix": False,
            "l_tr": 5,
            "l_t": 3,
            "m_tr": 18,
            "m_id": 37,
            "scale_gamma": 37,
            "n_copies_check": 5,
        },
    ))

    # C03..C07: Mode 2 — Exact rational LDL^T on ALL 5 symmetry blocks for 40(J + Q) >= 0 (strictly PD!)
    for idx, (btype, exp_rank) in enumerate([("B1", 1), ("B3", 3), ("B6", 6), ("B22", 22), ("B42", 42)], start=3):
        written.append(_write(
            f"C{idx:02d}_ldlt_j_plus_q_{btype.lower()}.json",
            f"C{idx:02d}",
            "symmetry_block_ldlt",
            {"block_type": btype, "operator": "J_plus_Q", "m_pi": m_list, "expected_rank": exp_rank},
        ))

    # C08..C10: Mode 2 — Exact rational LDL^T for 40(J - Q) >= 0 on B6 (full rank), B22 (rank 21, nullity 1), B42 (rank 40, nullity 2)
    written.append(_write(
        "C08_ldlt_j_minus_q_b6.json",
        "C08",
        "symmetry_block_ldlt",
        {"block_type": "B6", "operator": "J_minus_Q", "m_pi": m_list, "expected_rank": 6},
    ))
    written.append(_write(
        "C09_ldlt_j_minus_q_b22.json",
        "C09",
        "symmetry_block_ldlt",
        {"block_type": "B22", "operator": "J_minus_Q", "m_pi": m_list, "expected_rank": 21},
    ))
    written.append(_write(
        "C10_ldlt_j_minus_q_b42.json",
        "C10",
        "symmetry_block_ldlt",
        {"block_type": "B42", "operator": "J_minus_Q", "m_pi": m_list, "expected_rank": 40},
    ))

    # C11..C12: Mode 2 — Exact rational LDL^T for 40*Q^{Gamma_in} >= 0 on B22 (rank 22) and B42 (rank 42)
    written.append(_write(
        "C11_ldlt_q_gamma_in_b22.json",
        "C11",
        "symmetry_block_ldlt",
        {"block_type": "B22", "operator": "Q_gamma_in", "m_pi": m_list, "expected_rank": 22},
    ))
    written.append(_write(
        "C12_ldlt_q_gamma_in_b42.json",
        "C12",
        "symmetry_block_ldlt",
        {"block_type": "B42", "operator": "Q_gamma_in", "m_pi": m_list, "expected_rank": 42},
    ))

    # C13: Mode 3a — Exact entry-by-entry Eq. (2d) check (40J - 40Q)(|u> otimes |k,l>) = 0 on ALL 4096 x 64 = 262,144 entries!
    written.append(_write(
        "C13_eq2d_full_kernel_4096x64.json",
        "C13",
        "kernel_and_tensor_positivity",
        {
            "submode": "eq2d_kernel_audit",
            "m_pi": m_list,
            "check_all_4096_x_64": True,
        },
    ))

    # C14: Mode 3b — Odd-sign tensor-power positivity J^n - Q^n = 2 sum_{odd} at n=6 & Lemma 4 congruence
    written.append(_write(
        "C14_tensor_odd_sign_n6.json",
        "C14",
        "kernel_and_tensor_positivity",
        {
            "submode": "odd_sign_tensor_expansion",
            "n_copies": 6,
            "j_plus": _r(17, 5),
            "j_minus": _r(9, 7),
            "u_val": _r(8, 1),
            "v_val": _r(3, 1),
        },
    ))

    # C15: Mode 4a — Lemma 5 population split & near-tight rational Bell fidelity witness (s = 1207/1414 -> F = 6035/10000 < (1+sqrt(2))/4)
    # Choose s = 17/20 = 0.85 (near optimal (2+sqrt(2))/4 = 0.853553...), r = 3/20 = 0.15:
    # p00 = p11 = 17/40, p01 = p10 = 3/40. Exact (p00*p01*p10*p11)^(1/4) = sqrt(51)/40 = 0.178535...
    # Pick rational K = 71/400 = 0.1775 -> K^4 = 25411681 / 25600000000 <= 2601 / 2560000 = 26010000 / 25600000000!
    # F = (17/20 + 71/200) / 2 = 241 / 400 = 0.6025 (99.82% of (1+sqrt(2))/4 = 0.603553...)!
    # Split a_{0j} >= a_{1j}, b_{0j} <= b_{1j}:
    # a00 = 17/40, a10 = 1/40, b00 = 0, b10 = 2/40; a01 = 3/40, a11 = 3/40, b01 = 0, b11 = 14/40!
    # Check: a00+b00 = 17/40, a01+b01 = 3/40, a10+b10 = 3/40, a11+b11 = 17/40;
    # a00=17/40 >= a10=1/40, a01=3/40 >= a11=3/40, b00=0 <= b10=2/40, b01=0 <= b11=14/40!
    written.append(_write(
        "C15_lemma5_near_tight_fidelity.json",
        "C15",
        "coherence_and_bell_fidelity",
        {
            "submode": "lemma5_population_and_coherence",
            "a00": _r(17, 40),
            "a01": _r(3, 40),
            "a10": _r(1, 40),
            "a11": _r(3, 40),
            "b00": _r(0, 1),
            "b01": _r(0, 1),
            "b10": _r(2, 40),
            "b11": _r(14, 40),
            "coherence_K": _r(71, 400),
        },
    ))

    # C16: Mode 4b — Multi-Kraus separable sum Cauchy-Schwarz + explicit 1-copy Werner rank-2 projection (F_singlet = 13/43)
    written.append(_write(
        "C16_lemma6_kraus_sum_and_werner_proj.json",
        "C16",
        "coherence_and_bell_fidelity",
        {
            "submode": "separable_kraus_sum_and_werner_witness",
            "kraus_terms": [
                {"s": _r(17, 40), "r": _r(3, 40), "K": _r(71, 800)},
                {"s": _r(34, 80), "r": _r(6, 80), "K": _r(71, 800)},
                {"s": _r(1, 10), "r": _r(1, 10), "K": _r(1, 20)},
            ],
            "verify_werner_qubit_projection": True,
        },
    ))

    for p in written:
        res = verify_file(p)
        print(f"[GEN+PASS] {res['cert_id']} -> {p.name}")
    print(f"Generated and verified {len(written)} certificates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
