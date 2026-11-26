"""
NPT-BOUND-ENT-CERT-1.0: Zero-floating-point exact algebraic verifier for Islam Faisal's
"Bound Entanglement with Negative Partial Transpose Exists" (arXiv:2611.34921v1, Nov 25, 2026).

Strictly zero floating-point literals, zero float() calls, zero true-division (/ or /=),
and zero math/numpy imports. All arithmetic uses exact Python int and fractions.Fraction
(parsed from lowest-terms [num, den] pairs).
"""

from __future__ import annotations

import itertools
import json
import pathlib
import sys
from fractions import Fraction
from typing import Any

SCHEMA_VERSION = "NPT-BOUND-ENT-CERT-1.0"
MAX_JSON_BYTES = 1_000_000
MAX_RAT_ABS = 10**18
DIM_LOCAL = 8
DIM_TWO = 64
DIM_FOUR = 4096

# Canonical 24 permutations of (0, 1, 2, 3) in lexicographic order and Faisal's Appendix A integers m_pi.
CANONICAL_PERMS: tuple[tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))
CANONICAL_M_PI: tuple[int, ...] = (
    88, 77, 16, 24, 24, 16, 380, 40,
    -288, 128, -525, 760, -288, -525,
    884, -876, 612, -756, 128, 760,
    -876, 2060, -756, -172,
)
Q_SCALE = 40


class VerificationError(ValueError):
    """Raised whenever a certificate violates schema, bounds, or mathematical invariants."""


def _gcd(a: int, b: int) -> int:
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a


def _req_int(val: Any, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise VerificationError(f"Expected integer for {name}, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise VerificationError(f"{name}={val} below minimum {lo}")
    if hi is not None and val > hi:
        raise VerificationError(f"{name}={val} above maximum {hi}")
    return val


def _req_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise VerificationError(f"Expected non-empty string for {name}")
    return val


def _req_list(val: Any, name: str, min_len: int = 0, max_len: int = 4096) -> list[Any]:
    if not isinstance(val, list):
        raise VerificationError(f"Expected list for {name}")
    if len(val) < min_len or len(val) > max_len:
        raise VerificationError(f"{name} length {len(val)} out of range [{min_len}, {max_len}]")
    return val


def _req_bool(val: Any, name: str, default: bool = False) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise VerificationError(f"Expected boolean for {name}, got {type(val).__name__}")
    return val


def _req_dict(val: Any, name: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise VerificationError(f"Expected dict for {name}")
    return val


def _parse_rat(val: Any, name: str) -> Fraction:
    if not isinstance(val, list) or len(val) != 2:
        raise VerificationError(f"Expected [num, den] rational pair for {name}")
    num = _req_int(val[0], f"{name}[0]", -MAX_RAT_ABS, MAX_RAT_ABS)
    den = _req_int(val[1], f"{name}[1]", 1, MAX_RAT_ABS)
    if _gcd(num, den) != 1:
        raise VerificationError(f"Rational {name} not in lowest terms")
    return Fraction(num, den)


def _rat_pair(f: Fraction) -> list[int]:
    return [f.numerator, f.denominator]


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> Any:
    raise VerificationError(f"Illegal non-finite JSON constant: {token}")


def _reject_json_float(token: str) -> Any:
    raise VerificationError(f"Illegal floating-point JSON literal: {token}")


# ---------------------------------------------------------------------------
# Exact Matrix Constructors for J = J_C and 40 * Q on (C^8)^{otimes 4}
# ---------------------------------------------------------------------------

def j_entry(r: tuple[int, int, int, int], c: tuple[int, int, int, int]) -> int:
    """Exact integer entry of J = J_C = W (J_L otimes J_M) W^dagger on (A_in, B_in, A_out, B_out)."""
    jl = (5 if (r[0] == c[0] and r[2] == c[2]) else 0) - (3 if (r[0] == c[2] and r[2] == c[0]) else 0)
    if jl == 0:
        return 0
    jm = (18 if (r[1] == c[1] and r[3] == c[3]) else 0) + (37 if (r[1] == r[3] and c[1] == c[3]) else 0)
    return jl * jm


def q40_entry(
    r: tuple[int, int, int, int],
    c: tuple[int, int, int, int],
    m_pi: tuple[int, ...] = CANONICAL_M_PI,
) -> int:
    """Exact integer entry of 40 * Q = sum_{pi in S_4} m_pi B_pi where B_pi = U_pi^{Gamma_2}."""
    r_pt = (r[0], c[1], r[2], r[3])
    c_pt = (c[0], r[1], c[2], c[3])
    total = 0
    for pi, coeff in zip(CANONICAL_PERMS, m_pi):
        if (
            r_pt[0] == c_pt[pi[0]]
            and r_pt[1] == c_pt[pi[1]]
            and r_pt[2] == c_pt[pi[2]]
            and r_pt[3] == c_pt[pi[3]]
        ):
            total += coeff
    return total


def symmetry_block_basis(block_type: str) -> list[tuple[int, int, int, int]]:
    """Return canonical basis tuples |i, j, k, l> for each of the 5 Table I symmetry block types."""
    if block_type == "B1":
        return [(0, 1, 0, 0)]
    if block_type == "B3":
        return [(0, 2, 0, 1), (0, 2, 1, 0), (1, 2, 0, 0)]
    if block_type == "B6":
        return [(a, 3, b, c) for (a, b, c) in itertools.permutations([0, 1, 2])]
    if block_type == "B22":
        out = [(0, 0, 0, 0)]
        for j in range(1, DIM_LOCAL):
            for a, b, c in sorted(set(itertools.permutations([0, 0, j]))):
                out.append((a, j, b, c))
        return out
    if block_type == "B42":
        out = [(a, 0, b, c) for (a, b, c) in sorted(set(itertools.permutations([0, 0, 1])))]
        out.extend((a, 1, b, c) for (a, b, c) in sorted(set(itertools.permutations([0, 1, 1]))))
        for j in range(2, DIM_LOCAL):
            for a, b, c in itertools.permutations([0, 1, j]):
                out.append((a, j, b, c))
        return out
    raise VerificationError(f"Unknown symmetry block_type: {block_type}")


def exact_rational_ldlt(mat: list[list[int]]) -> tuple[bool, int, int, list[Fraction]]:
    """
    Exact rational pivoted LDL^T check for positive semidefiniteness of a real symmetric integer matrix.
    Uses ONLY exact Fraction multiplication by reciprocal (no / operator!).
    Returns (is_psd, rank, nullity, pivots).
    """
    n = len(mat)
    if n == 0:
        raise VerificationError("Empty matrix in LDL^T")
    A: list[list[Fraction]] = [[Fraction(x, 1) for x in row] for row in mat]
    for i in range(n):
        if len(A[i]) != n:
            raise VerificationError("Non-square matrix in LDL^T")
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                raise VerificationError(f"Matrix not symmetric at ({i},{j})")

    pivots: list[Fraction] = []
    for k in range(n):
        piv: int | None = None
        for p in range(k, n):
            if A[p][p] < 0:
                return False, len(pivots), n - len(pivots), pivots + [A[p][p]]
            if A[p][p] > 0:
                piv = p
                break
        if piv is None:
            # All remaining diagonals are 0: PSD iff all remaining off-diagonals are 0
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != 0:
                        return False, len(pivots), n - len(pivots), pivots
            pivots.extend([Fraction(0, 1)] * (n - k))
            break
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for row in A:
                row[k], row[piv] = row[piv], row[k]
        d = A[k][k]
        pivots.append(d)
        inv_d = Fraction(d.denominator, d.numerator)
        for i in range(k + 1, n):
            aik = A[i][k]
            if aik != 0:
                factor = aik * inv_d
                for j in range(k + 1, n):
                    A[i][j] -= factor * A[k][j]
                A[i][k] = Fraction(0, 1)
    rank = sum(1 for p in pivots if p > 0)
    return True, rank, n - rank, pivots


# ---------------------------------------------------------------------------
# Mode 1: werner_and_local_maps (Lemmas 1 & 2, Sec. 4 non-copositivity)
# ---------------------------------------------------------------------------

def _verify_mode1(payload: dict[str, Any]) -> dict[str, Any]:
    d = _req_int(payload.get("local_dim"), "local_dim", 2, 16)
    alpha = _req_int(payload.get("werner_alpha"), "werner_alpha", 1, 10**6)
    beta = _req_int(payload.get("werner_beta"), "werner_beta", 1, 10**6)
    denom = _req_int(payload.get("werner_denom"), "werner_denom", 1, 10**9)

    # Lemma 1: rho = (alpha I - beta SWAP) / denom on C^d otimes C^d
    trace_val = alpha * d * d - beta * d
    if trace_val != denom:
        raise VerificationError(f"Trace mismatch: {trace_val} != {denom}")
    eig_sym = alpha - beta
    eig_antisym = alpha + beta
    if eig_sym <= 0 or eig_antisym <= 0:
        raise VerificationError("Werner operator is not positive definite")
    pt_eig_u = alpha - beta * d
    if pt_eig_u >= 0:
        raise VerificationError("Werner state is PPT (not NPT)")

    # Explicit matrix check on C^d x C^d when d <= 8: construct exact d^2 x d^2 rho, take partial transpose, multiply |u>
    dim2 = d * d
    check_explicit = _req_bool(payload.get("verify_explicit_matrix"), "verify_explicit_matrix", False)
    if check_explicit:
        if d > 8:
            raise VerificationError("Explicit matrix check restricted to d <= 8")
        rho_mat = [[0] * dim2 for _ in range(dim2)]
        for i in range(d):
            for j in range(d):
                r_idx = i * d + j
                rho_mat[r_idx][r_idx] += alpha
                rho_mat[r_idx][j * d + i] -= beta
        # Literal partial transpose on second tensor factor: (rho^Gamma)_{(i,j),(k,l)} = rho_{(i,l),(k,j)}
        rho_pt = [[0] * dim2 for _ in range(dim2)]
        for i in range(d):
            for j in range(d):
                r_idx = i * d + j
                for k in range(d):
                    for l in range(d):
                        rho_pt[r_idx][k * d + l] = rho_mat[i * d + l][k * d + j]
        u_vec = [1 if (r // d) == (r % d) else 0 for r in range(dim2)]
        for r_idx in range(dim2):
            prod_r = sum(rho_pt[r_idx][c_idx] * u_vec[c_idx] for c_idx in range(dim2))
            if prod_r != pt_eig_u * u_vec[r_idx]:
                raise VerificationError(f"Explicit partial transpose eigenvector mismatch at row {r_idx}")

    # Lemma 2: L(X) = l_tr Tr(X) I - l_t X^T, M(X) = m_tr Tr(X) I + m_id X
    l_tr = _req_int(payload.get("l_tr"), "l_tr", 1, 10**6)
    l_t = _req_int(payload.get("l_t"), "l_t", 1, 10**6)
    m_tr = _req_int(payload.get("m_tr"), "m_tr", 1, 10**6)
    m_id = _req_int(payload.get("m_id"), "m_id", 1, 10**6)
    scale_gamma = _req_int(payload.get("scale_gamma"), "scale_gamma", 1, 10**6)

    jl_eigs = [l_tr - l_t, l_tr + l_t]
    jm_eigs = [m_tr, m_tr + m_id * d]
    if min(jl_eigs) < 0 or min(jm_eigs) < 0:
        raise VerificationError("Local map L or M is not completely positive")

    # C(|u><u|) = (l_tr*m_tr*d + l_tr*m_id - l_t*m_tr) I - (l_t*m_id) SWAP
    c_I = l_tr * m_tr * d + l_tr * m_id - l_t * m_tr
    c_SWAP = l_t * m_id
    if c_I != scale_gamma * alpha or c_SWAP != scale_gamma * beta:
        raise VerificationError(
            f"C(|u><u|) coefficient mismatch: ({c_I}, {c_SWAP}) != {scale_gamma}*({alpha}, {beta})"
        )

    # Sec. 4 non-complete-copositivity: J_{L o T} = l_tr I - l_t |u><u|, J_{M o T} = m_tr I + m_id SWAP
    jlt_neg = l_tr - l_t * d
    jmt_neg = m_tr - m_id
    jmt_pos = m_tr + m_id
    if jlt_neg >= 0 or jmt_neg >= 0 or jmt_pos <= 0:
        raise VerificationError("Expected negative eigenvalues in J_{L o T} and J_{M o T}")

    n_copies = _req_int(payload.get("n_copies_check", 1), "n_copies_check", 1, 20)
    cn_copos_neg_eig = jlt_neg * jmt_pos * ((l_tr * jmt_pos) ** (n_copies - 1))
    if cn_copos_neg_eig >= 0:
        raise VerificationError("Expected strictly negative eigenvalue for J_{C_n o T}")

    return {
        "mode": "werner_and_local_maps",
        "local_dim": d,
        "dim_bipartite": dim2,
        "werner_denom": denom,
        "werner_eigs": [eig_sym, eig_antisym],
        "pt_eig_u": _rat_pair(Fraction(pt_eig_u, denom)),
        "jl_eigs": jl_eigs,
        "jm_eigs": jm_eigs,
        "c_u_coeffs": [c_I, c_SWAP],
        "scale_gamma": scale_gamma,
        "jlt_neg_eig": jlt_neg,
        "jmt_eigs": [jmt_neg, jmt_pos],
        "n_copies_check": n_copies,
        "cn_copos_neg_eig": cn_copos_neg_eig,
    }


# ---------------------------------------------------------------------------
# Mode 2: symmetry_block_ldlt (Lemma 3 & Appendix A Table I)
# ---------------------------------------------------------------------------

def _verify_mode2(payload: dict[str, Any]) -> dict[str, Any]:
    block_type = _req_str(payload.get("block_type"), "block_type")
    operator = _req_str(payload.get("operator"), "operator")
    m_pi_raw = _req_list(payload.get("m_pi"), "m_pi", 24, 24)
    m_pi = tuple(_req_int(x, f"m_pi[{i}]", -10**6, 10**6) for i, x in enumerate(m_pi_raw))

    basis = symmetry_block_basis(block_type)
    dim = len(basis)

    if operator == "J_plus_Q":
        mat = [[Q_SCALE * j_entry(r, c) + q40_entry(r, c, m_pi) for c in basis] for r in basis]
    elif operator == "J_minus_Q":
        mat = [[Q_SCALE * j_entry(r, c) - q40_entry(r, c, m_pi) for c in basis] for r in basis]
    elif operator == "Q_gamma_in":
        basis_sw = [(r[1], r[0], r[2], r[3]) for r in basis]
        mat = [
            [q40_entry((c[0], c[1], r[2], r[3]), (r[0], r[1], c[2], c[3]), m_pi) for c in basis_sw]
            for r in basis_sw
        ]
    else:
        raise VerificationError(f"Unknown operator '{operator}' (expected J_plus_Q, J_minus_Q, Q_gamma_in)")

    is_psd, rank, nullity, pivots = exact_rational_ldlt(mat)
    if not is_psd:
        raise VerificationError(f"Block {block_type} of {operator} is NOT positive semidefinite")

    expected_rank = payload.get("expected_rank")
    if expected_rank is not None:
        exp_r = _req_int(expected_rank, "expected_rank", 0, dim)
        if rank != exp_r:
            raise VerificationError(f"Rank mismatch for {block_type} {operator}: got {rank}, expected {exp_r}")

    pos_pivots = [p for p in pivots if p > 0]
    min_pos_pivot = min(pos_pivots) if pos_pivots else Fraction(0, 1)
    max_pivot = max(pos_pivots) if pos_pivots else Fraction(0, 1)
    trace_block = sum(mat[i][i] for i in range(dim))

    return {
        "mode": "symmetry_block_ldlt",
        "block_type": block_type,
        "operator": operator,
        "block_dim": dim,
        "is_psd": True,
        "rank": rank,
        "nullity": nullity,
        "trace_scaled40": trace_block,
        "min_pos_pivot_scaled40": _rat_pair(min_pos_pivot),
        "max_pivot_scaled40": _rat_pair(max_pivot),
    }


# ---------------------------------------------------------------------------
# Mode 3: kernel_and_tensor_positivity (Eq. 2d & Lemma 4)
# ---------------------------------------------------------------------------

def _verify_mode3(payload: dict[str, Any]) -> dict[str, Any]:
    submode = _req_str(payload.get("submode"), "submode")

    if submode == "eq2d_kernel_audit":
        m_pi_raw = _req_list(payload.get("m_pi"), "m_pi", 24, 24)
        m_pi = tuple(_req_int(x, f"m_pi[{i}]", -10**6, 10**6) for i, x in enumerate(m_pi_raw))
        check_all = _req_bool(payload.get("check_all_4096_x_64"), "check_all_4096_x_64", False)
        if check_all:
            pairs = [(k, l) for k in range(DIM_LOCAL) for l in range(DIM_LOCAL)]
        else:
            raw_pairs = _req_list(payload.get("output_pairs"), "output_pairs", 1, 64)
            pairs = []
            seen: set[tuple[int, int]] = set()
            for idx, pr in enumerate(raw_pairs):
                pl = _req_list(pr, f"output_pairs[{idx}]", 2, 2)
                k = _req_int(pl[0], f"output_pairs[{idx}][0]", 0, DIM_LOCAL - 1)
                l = _req_int(pl[1], f"output_pairs[{idx}][1]", 0, DIM_LOCAL - 1)
                if (k, l) in seen:
                    raise VerificationError(f"Duplicate output pair ({k},{l})")
                seen.add((k, l))
                pairs.append((k, l))

        entries_checked = 0
        # Fast exact sparse evaluation of sum_{a=0..7} (40*J - 40*Q)_{(r0,r1,r2,r3), (a,a,k,l)}
        # Notice: for each (k, l), only rows r whose multiset {r0,r2,r3} and r1 match a permutation of (a,a,k,l) can be nonzero,
        # OR we can loop cleanly over all 4096 rows r: 4096 * len(pairs) * 8 is tiny when vectorized in pure Python!
        # Let's pre-check exact 4096 partition counts too.
        block_counts = [("B1", 1, 56), ("B3", 3, 336), ("B6", 6, 280), ("B22", 22, 8), ("B42", 42, 28)]
        total_dim = sum(sz * mult for _, sz, mult in block_counts)
        if total_dim != DIM_FOUR:
            raise VerificationError("Block partition does not sum to 4096")

        # Fast exact sparse evaluation of M[r, (k, l)] = sum_{a=0..7} (40*J - 40*Q)_{r, (a, a, k, l)}
        # Over ALL 4096 rows r and all requested output pairs (k, l) over exact Z.
        # Notice: for each (a, k, l) and each permutation pi of (0,1,2,3):
        #   r_pt = (r0, a, r2, r3), c_pt = (a, r1, k, l)
        #   condition r_pt[t] == c_pt[pi[t]] uniquely determines (r0, r1, r2, r3) when pi maps 1 -> some slot!
        # Even simpler and 100% direct: iterate over (a, k, l, r1) (only 8*64*8 = 4096 tuples!) and each pi in S_4:
        # c_pt = (a, r1, k, l) -> r_pt = (c_pt[pi[0]], c_pt[pi[1]], c_pt[pi[2]], c_pt[pi[3]]).
        # Requirement r_pt[1] == c[1] == a uniquely filters valid terms and gives r = (r_pt[0], r1, r_pt[2], r_pt[3])!
        # Total work for ALL 262,144 entries: 4096 * 24 = 98,304 integer ops (< 0.05s)!
        pair_to_idx = {pr: i for i, pr in enumerate(pairs)}
        num_pairs = len(pairs)
        accum: dict[tuple[int, int, int, int, int], int] = {}

        # 1. Exact contribution of +40 * J_{(r0,r1,r2,r3), (a,a,k,l)} summed over a=0..7
        # J_L(r0,r2; a,k): 5 if (r0==a and r2==k) else 0, minus 3 if (r0==k and r2==a) else 0
        # J_M(r1,r3; a,l): 18 if (r1==a and r3==l) else 0, plus 37 if (r1==r3 and a==l) else 0
        for p_idx, (k, l) in enumerate(pairs):
            for a in range(DIM_LOCAL):
                jl_terms = [(a, k, 5), (k, a, -3)]
                jm_terms: list[tuple[int, int, int]] = [(a, l, 18)]
                if a == l:
                    for x in range(DIM_LOCAL):
                        jm_terms.append((x, x, 37))
                for r0, r2, w_l in jl_terms:
                    for r1, r3, w_m in jm_terms:
                        key = (r0, r1, r2, r3, p_idx)
                        accum[key] = accum.get(key, 0) + Q_SCALE * w_l * w_m

        # 2. Exact contribution of -40 * Q_{(r0,r1,r2,r3), (a,a,k,l)} summed over a=0..7
        for p_idx, (k, l) in enumerate(pairs):
            for a in range(DIM_LOCAL):
                for r1 in range(DIM_LOCAL):
                    c_pt = (a, r1, k, l)
                    for pi, coeff in zip(CANONICAL_PERMS, m_pi):
                        if c_pt[pi[1]] == a:
                            r0 = c_pt[pi[0]]
                            r2 = c_pt[pi[2]]
                            r3 = c_pt[pi[3]]
                            key = (r0, r1, r2, r3, p_idx)
                            accum[key] = accum.get(key, 0) - coeff

        for key, val in accum.items():
            if val != 0:
                r0, r1, r2, r3, p_idx = key
                raise VerificationError(
                    f"Eq. (2d) violation at row {(r0, r1, r2, r3)}, out {pairs[p_idx]}: sum={val}"
                )
        entries_checked = DIM_FOUR * num_pairs

        out_res: dict[str, Any] = {
            "mode": "kernel_and_tensor_positivity",
            "submode": submode,
            "output_pairs_checked": len(pairs),
            "entries_checked": entries_checked,
            "violations": 0,
            "total_hilbert_dim": total_dim,
        }
        if check_all:
            # Genuinely run exact rational LDL^T across all 5 symmetry blocks of 40*(J - Q)
            # for the supplied m_pi to verify PSD and exact kernel dimension == 64 (rejecting Q = J, etc.).
            total_rank = 0
            total_nullity = 0
            for bname, _, mult in block_counts:
                basis_b = symmetry_block_basis(bname)
                mat_b = [[Q_SCALE * j_entry(r, c) - q40_entry(r, c, m_pi) for c in basis_b] for r in basis_b]
                is_psd_b, rank_b, null_b, _ = exact_rational_ldlt(mat_b)
                if not is_psd_b:
                    raise VerificationError(f"Full kernel audit failed: 40*(J-Q) on {bname} is not PSD")
                total_rank += rank_b * mult
                total_nullity += null_b * mult
            if total_nullity != DIM_TWO or total_rank != DIM_FOUR - DIM_TWO:
                raise VerificationError(
                    f"Exact kernel dimension mismatch: got nullity={total_nullity}, rank={total_rank} (expected 64, 4032)"
                )
            out_res["exact_kernel_dim"] = total_nullity
            out_res["exact_jminusq_rank"] = total_rank
        else:
            out_res["verified_kernel_lower_bound"] = len(pairs)
        return out_res

    if submode == "odd_sign_tensor_expansion":
        n_copies = _req_int(payload.get("n_copies"), "n_copies", 1, 10)
        j_plus = _parse_rat(payload.get("j_plus"), "j_plus")
        j_minus = _parse_rat(payload.get("j_minus"), "j_minus")
        if j_plus < 0 or j_minus < 0:
            raise VerificationError("j_plus and j_minus must be nonnegative")
        J = j_plus + j_minus
        Q = j_plus - j_minus
        lhs = J**n_copies - Q**n_copies
        # Explicit sum over all 2^n sign strings with odd number of minus signs
        odd_sum = Fraction(0, 1)
        odd_count = 0
        for bits in itertools.product((0, 1), repeat=n_copies):
            m_c = sum(bits)
            if m_c % 2 == 1:
                term = Fraction(1, 1)
                for b in bits:
                    term *= j_minus if b == 1 else j_plus
                odd_sum += term
                odd_count += 1
        rhs = 2 * odd_sum
        if lhs != rhs:
            raise VerificationError("Odd-sign tensor-power identity failed")
        if lhs < 0:
            raise VerificationError("J^n - Q^n is negative")
        if odd_count != 2 ** (n_copies - 1):
            raise VerificationError("Odd sign-string count mismatch")

        # Also check Lemma 4 block congruence E * [[u^2, vu], [uv, v^2]] * E^T == [[w^2, vw], [wv, v^2]]
        u_val = _parse_rat(payload.get("u_val"), "u_val")
        v_val = _parse_rat(payload.get("v_val"), "v_val")
        w_val = u_val - v_val
        b00 = u_val * u_val - v_val * u_val - u_val * v_val + v_val * v_val
        b01 = v_val * u_val - v_val * v_val
        b10 = u_val * v_val - v_val * v_val
        b11 = v_val * v_val
        if (b00, b01, b10, b11) != (w_val * w_val, v_val * w_val, w_val * v_val, v_val * v_val):
            raise VerificationError("Lemma 4 block congruence identity failed")

        return {
            "mode": "kernel_and_tensor_positivity",
            "submode": submode,
            "n_copies": n_copies,
            "odd_sign_terms": odd_count,
            "j_pow_minus_q_pow": _rat_pair(lhs),
            "congruence_verified": True,
        }

    raise VerificationError(f"Unknown Mode 3 submode: {submode}")


# ---------------------------------------------------------------------------
# Mode 4: coherence_and_bell_fidelity (Lemmas 5 & 6, Theorem 1)
# ---------------------------------------------------------------------------

def _verify_mode4(payload: dict[str, Any]) -> dict[str, Any]:
    submode = _req_str(payload.get("submode"), "submode")

    if submode == "lemma5_population_and_coherence":
        # Verify Step 1-5 population split and K^4 <= p00*p01*p10*p11
        a00 = _parse_rat(payload.get("a00"), "a00")
        a01 = _parse_rat(payload.get("a01"), "a01")
        a10 = _parse_rat(payload.get("a10"), "a10")
        a11 = _parse_rat(payload.get("a11"), "a11")
        b00 = _parse_rat(payload.get("b00"), "b00")
        b01 = _parse_rat(payload.get("b01"), "b01")
        b10 = _parse_rat(payload.get("b10"), "b10")
        b11 = _parse_rat(payload.get("b11"), "b11")
        K_val = _parse_rat(payload.get("coherence_K"), "coherence_K")

        for name, v in [
            ("a00", a00), ("a01", a01), ("a10", a10), ("a11", a11),
            ("b00", b00), ("b01", b01), ("b10", b10), ("b11", b11),
            ("coherence_K", K_val),
        ]:
            if v < 0:
                raise VerificationError(f"{name} must be nonnegative")

        if a00 < a10 or a01 < a11:
            raise VerificationError("Violates Eq. (8): a_{0j} >= a_{1j}")
        if b00 > b10 or b01 > b11:
            raise VerificationError("Violates Eq. (8): b_{0j} <= b_{1j}")

        p00, p01, p10, p11 = a00 + b00, a01 + b01, a10 + b10, a11 + b11
        total_p = p00 + p01 + p10 + p11
        if total_p <= 0:
            raise VerificationError("Total population must be positive")

        # Step 4 domination checks
        if not (a00 * a11 <= p00 * p01 and b00 * b11 <= p10 * p11 and b00 * a11 <= p01 * p10):
            raise VerificationError("Step 4 population domination failed")

        # Eq. (4) cleared to 4th power: K^4 <= p00 * p01 * p10 * p11
        prod4 = p00 * p01 * p10 * p11
        if K_val**4 > prod4:
            raise VerificationError("Violates Lemma 5 Eq. (4): K^4 <= p00*p01*p10*p11")

        # Lemma 6 Eq. (10): s = p00 + p11, r = p01 + p10, 4*K^2 <= s*r
        s = p00 + p11
        r = p01 + p10
        if 4 * (K_val**2) > s * r:
            raise VerificationError("Violates Lemma 6 Eq. (10): 4*K^2 <= s*r")

        # Normalized Bell fidelity F = (s + 2*K) / (2*(s + r)) satisfies (4*F - 1)^2 <= 2
        inv_tot = Fraction(total_p.denominator, total_p.numerator)
        F_val = (s + 2 * K_val) * Fraction(1, 2) * inv_tot
        diff_sq = (4 * F_val - 1) ** 2
        if diff_sq > 2:
            raise VerificationError("Bell fidelity exceeds (1 + sqrt(2))/4 ceiling!")
        if F_val >= Fraction(61, 100):
            raise VerificationError("Bell fidelity not strictly below 0.61")

        return {
            "mode": "coherence_and_bell_fidelity",
            "submode": submode,
            "populations": [_rat_pair(p00), _rat_pair(p01), _rat_pair(p10), _rat_pair(p11)],
            "s_val": _rat_pair(s),
            "r_val": _rat_pair(r),
            "K_fourth": _rat_pair(K_val**4),
            "prod4": _rat_pair(prod4),
            "bell_fidelity": _rat_pair(F_val),
            "cleared_4F_minus_1_sq": _rat_pair(diff_sq),
        }

    if submode == "separable_kraus_sum_and_werner_witness":
        # Verify Lemma 6 Kraus sum Cauchy-Schwarz + explicit 1-copy product Kraus operator on rho=(23I-3SWAP)/1448
        kraus_raw = _req_list(payload.get("kraus_terms"), "kraus_terms", 1, 64)
        sum_s = Fraction(0, 1)
        sum_r = Fraction(0, 1)
        sum_k = Fraction(0, 1)
        for idx, kt in enumerate(kraus_raw):
            kd = _req_dict(kt, f"kraus_terms[{idx}]")
            sk = _parse_rat(kd.get("s"), f"kraus_terms[{idx}].s")
            rk = _parse_rat(kd.get("r"), f"kraus_terms[{idx}].r")
            kk = _parse_rat(kd.get("K"), f"kraus_terms[{idx}].K")
            if sk < 0 or rk < 0 or kk < 0:
                raise VerificationError(f"Negative entry in kraus_terms[{idx}]")
            if 4 * kk * kk > sk * rk:
                raise VerificationError(f"Term {idx} violates 4*K^2 <= s*r")
            sum_s += sk
            sum_r += rk
            sum_k += kk

        total = sum_s + sum_r
        if total <= 0:
            raise VerificationError("Zero total success probability across Kraus terms")
        if 4 * sum_k * sum_k > sum_s * sum_r:
            raise VerificationError("Kraus sum violates Cauchy-Schwarz bound 4*(sum K)^2 <= (sum s)(sum r)")

        inv_tot = Fraction(total.denominator, total.numerator)
        F_sum = (sum_s + 2 * sum_k) * Fraction(1, 2) * inv_tot
        if (4 * F_sum - 1) ** 2 > 2:
            raise VerificationError("Kraus-sum Bell fidelity exceeds (1 + sqrt(2))/4")

        # Optional explicit rank-2 projection check on single copy of rho = (23I - 3 SWAP)/1448:
        # Projecting onto qubit subspaces span{|0>,|1>} x span{|0>,|1>} builds the exact 4x4 matrix!
        werner_proj_fidelity = None
        werner_phi_fidelity = None
        if _req_bool(payload.get("verify_werner_qubit_projection"), "verify_werner_qubit_projection", False):
            m_proj = [[0] * 4 for _ in range(4)]
            for i in range(2):
                for j in range(2):
                    r_idx = 2 * i + j
                    for k in range(2):
                        for l in range(2):
                            c_idx = 2 * k + l
                            m_proj[r_idx][c_idx] = (23 if (i == k and j == l) else 0) - (3 if (i == l and j == k) else 0)
            trace_proj = sum(m_proj[r][r] for r in range(4))
            psi_minus = [0, 1, -1, 0]
            phi_plus = [1, 0, 0, 1]
            num_psi = sum(psi_minus[r] * m_proj[r][c] * psi_minus[c] for r in range(4) for c in range(4))
            num_phi = sum(phi_plus[r] * m_proj[r][c] * phi_plus[c] for r in range(4) for c in range(4))
            fid_singlet = Fraction(num_psi, 2 * trace_proj)
            fid_phi = Fraction(num_phi, 2 * trace_proj)
            if fid_singlet != Fraction(13, 43) or fid_phi != Fraction(10, 43):
                raise VerificationError(f"Exact 1-copy projection fidelity mismatch: {fid_singlet}, {fid_phi}")
            if (4 * fid_singlet - 1) ** 2 > 2 or (4 * fid_phi - 1) ** 2 > 2:
                raise VerificationError("1-copy projected fidelity violates ceiling")
            werner_proj_fidelity = _rat_pair(fid_singlet)
            werner_phi_fidelity = _rat_pair(fid_phi)

        return {
            "mode": "coherence_and_bell_fidelity",
            "submode": submode,
            "num_kraus_terms": len(kraus_raw),
            "sum_s": _rat_pair(sum_s),
            "sum_r": _rat_pair(sum_r),
            "sum_K": _rat_pair(sum_k),
            "bell_fidelity": _rat_pair(F_sum),
            "cleared_4F_minus_1_sq": _rat_pair((4 * F_sum - 1) ** 2),
            "werner_1copy_singlet_fidelity": werner_proj_fidelity,
            "werner_1copy_phi_plus_fidelity": werner_phi_fidelity,
        }

    raise VerificationError(f"Unknown Mode 4 submode: {submode}")


# ---------------------------------------------------------------------------
# Entry Points & CLI
# ---------------------------------------------------------------------------

def verify_certificate(cert: Any) -> dict[str, Any]:
    root = _req_dict(cert, "certificate")
    if root.get("schema_version") != SCHEMA_VERSION:
        raise VerificationError(f"Invalid schema_version: {root.get('schema_version')!r}")
    cert_id = _req_str(root.get("cert_id"), "cert_id")
    mode = _req_str(root.get("mode"), "mode")
    payload = _req_dict(root.get("payload"), "payload")

    if mode == "werner_and_local_maps":
        res = _verify_mode1(payload)
    elif mode == "symmetry_block_ldlt":
        res = _verify_mode2(payload)
    elif mode == "kernel_and_tensor_positivity":
        res = _verify_mode3(payload)
    elif mode == "coherence_and_bell_fidelity":
        res = _verify_mode4(payload)
    else:
        raise VerificationError(f"Unknown verification mode: {mode!r}")

    res["cert_id"] = cert_id
    res["schema_version"] = SCHEMA_VERSION
    return res


def verify_file(path: str | pathlib.Path) -> dict[str, Any]:
    p = pathlib.Path(path)
    if not p.is_file():
        raise VerificationError(f"Certificate path is not a regular file: {p}")
    size = p.stat().st_size
    if size <= 0 or size > MAX_JSON_BYTES:
        raise VerificationError(f"Certificate file size {size} out of bounds (1..{MAX_JSON_BYTES})")
    try:
        raw_text = p.read_text(encoding="utf-8")
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_reject_json_constant,
            parse_float=_reject_json_float,
        )
    except (OSError, UnicodeDecodeError, RecursionError, ValueError) as exc:
        raise VerificationError(f"Malformed JSON in {p.name}: {exc}") from exc
    return verify_certificate(parsed)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python -m src.npt_bound_ent_verifier <file.json | dir>", file=sys.stderr)
        return 2
    targets: list[pathlib.Path] = []
    for a in args:
        p = pathlib.Path(a)
        if p.is_dir():
            targets.extend(sorted(p.glob("*.json")))
        else:
            targets.append(p)
    if not targets:
        print("No JSON certificate files found.", file=sys.stderr)
        return 2
    for t in targets:
        res = verify_file(t)
        print(f"[PASS] {res['cert_id']} ({res['mode']})")
    print(f"Verified {len(targets)}/{len(targets)} certificates successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
