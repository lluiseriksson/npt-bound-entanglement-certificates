"""Comprehensive unit, forgery, AST zero-float, and full 15-block LDL^T tests for NPT-BOUND-ENT-CERT-1.0."""

from __future__ import annotations

import ast
import copy
import json
import pathlib
import sys
from fractions import Fraction

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import npt_bound_ent_verifier as V

CERTS_DIR = ROOT / "certificates"


def _load(name: str) -> dict:
    return json.loads((CERTS_DIR / name).read_text(encoding="utf-8"))


# 1. Strict Zero-Float AST & Import Audit on src/npt_bound_ent_verifier.py
def test_ast_zero_float_and_no_forbidden_imports() -> None:
    src_path = ROOT / "src" / "npt_bound_ent_verifier.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            pytest.fail(f"Forbidden float literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            pytest.fail(f"Forbidden float() call at line {node.lineno}")
        if isinstance(node, (ast.Div, ast.FloorDiv)) and isinstance(node, ast.Div):
            pytest.fail(f"Forbidden true-division operator / at line {node.lineno}")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            pytest.fail(f"Forbidden true-division /= at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"math", "numpy", "scipy", "decimal"}
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"math", "numpy", "scipy", "decimal"}


# 2. All 16 canonical certificates pass verify_file
@pytest.mark.parametrize("cert_path", sorted(CERTS_DIR.glob("*.json")), ids=lambda p: p.name)
def test_all_16_canonical_certificates_pass(cert_path: pathlib.Path) -> None:
    res = V.verify_file(cert_path)
    assert res["schema_version"] == V.SCHEMA_VERSION
    assert res["cert_id"].startswith("C")


# 3. Exhaustive 15-block LDL^T matrix check (all 5 block types x all 3 operators = 15 checks)
@pytest.mark.parametrize(
    "block_type,operator,expected_rank,expected_nullity",
    [
        ("B1", "J_plus_Q", 1, 0),
        ("B3", "J_plus_Q", 3, 0),
        ("B6", "J_plus_Q", 6, 0),
        ("B22", "J_plus_Q", 22, 0),
        ("B42", "J_plus_Q", 42, 0),
        ("B1", "J_minus_Q", 1, 0),
        ("B3", "J_minus_Q", 3, 0),
        ("B6", "J_minus_Q", 6, 0),
        ("B22", "J_minus_Q", 21, 1),
        ("B42", "J_minus_Q", 40, 2),
        ("B1", "Q_gamma_in", 1, 0),
        ("B3", "Q_gamma_in", 3, 0),
        ("B6", "Q_gamma_in", 6, 0),
        ("B22", "Q_gamma_in", 22, 0),
        ("B42", "Q_gamma_in", 42, 0),
    ],
)
def test_exhaustive_15_symmetry_blocks_ldlt(
    block_type: str, operator: str, expected_rank: int, expected_nullity: int
) -> None:
    cert = {
        "schema_version": V.SCHEMA_VERSION,
        "cert_id": f"TEST-{block_type}-{operator}",
        "mode": "symmetry_block_ldlt",
        "payload": {
            "block_type": block_type,
            "operator": operator,
            "m_pi": list(V.CANONICAL_M_PI),
            "expected_rank": expected_rank,
        },
    }
    res = V.verify_certificate(cert)
    assert res["is_psd"] is True
    assert res["rank"] == expected_rank
    assert res["nullity"] == expected_nullity


# 4. Exact numerical sanity checks on C01, C09, C10, C13, C15, C16
def test_c01_werner_exact_metrics() -> None:
    res = V.verify_file(CERTS_DIR / "C01_werner_d8_local_maps_n1.json")
    assert res["werner_denom"] == 1448
    assert res["werner_eigs"] == [20, 26]
    assert res["pt_eig_u"] == [-1, 1448]
    assert res["jl_eigs"] == [2, 8]
    assert res["jm_eigs"] == [18, 314]
    assert res["c_u_coeffs"] == [851, 111]
    assert res["jlt_neg_eig"] == -19
    assert res["jmt_eigs"] == [-19, 55]
    assert res["cn_copos_neg_eig"] == -1045


def test_c13_full_eq2d_kernel_count() -> None:
    res = V.verify_file(CERTS_DIR / "C13_eq2d_full_kernel_4096x64.json")
    assert res["entries_checked"] == 4096 * 64
    assert res["violations"] == 0
    assert res["exact_kernel_dim"] == 64
    assert res["exact_jminusq_rank"] == 4032


def test_c15_c16_fidelity_exact_metrics() -> None:
    r15 = V.verify_file(CERTS_DIR / "C15_lemma5_near_tight_fidelity.json")
    assert r15["bell_fidelity"] == [241, 400]
    assert Fraction(*r15["cleared_4F_minus_1_sq"]) <= 2
    r16 = V.verify_file(CERTS_DIR / "C16_lemma6_kraus_sum_and_werner_proj.json")
    assert r16["werner_1copy_singlet_fidelity"] == [13, 43]


# 5. Adversarial Forgery Rejection Tests
def test_reject_float_json_literal(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "float_bad.json"
    p.write_text('{"schema_version":"NPT-BOUND-ENT-CERT-1.0","x":1.5}', encoding="utf-8")
    with pytest.raises(V.VerificationError, match="floating-point"):
        V.verify_file(p)


def test_reject_duplicate_json_key(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "dup.json"
    p.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(V.VerificationError, match="Duplicate"):
        V.verify_file(p)


def test_reject_non_reduced_rational() -> None:
    c = _load("C15_lemma5_near_tight_fidelity.json")
    c["payload"]["coherence_K"] = [142, 800]
    with pytest.raises(V.VerificationError, match="lowest terms"):
        V.verify_certificate(c)


def test_reject_ppt_werner_state() -> None:
    c = _load("C01_werner_d8_local_maps_n1.json")
    c["payload"]["werner_alpha"] = 25
    c["payload"]["werner_beta"] = 3
    c["payload"]["werner_denom"] = 25 * 64 - 3 * 8
    with pytest.raises(V.VerificationError, match="PPT"):
        V.verify_certificate(c)


def test_reject_perturbed_m_pi_breaks_psd() -> None:
    c = _load("C09_ldlt_j_minus_q_b22.json")
    c["payload"]["m_pi"][0] += 100
    with pytest.raises(V.VerificationError, match="NOT positive semidefinite"):
        V.verify_certificate(c)


def test_reject_perturbed_m_pi_breaks_eq2d() -> None:
    c = {
        "schema_version": V.SCHEMA_VERSION,
        "cert_id": "BAD-EQ2D",
        "mode": "kernel_and_tensor_positivity",
        "payload": {
            "submode": "eq2d_kernel_audit",
            "m_pi": [x + (1 if i == 0 else 0) for i, x in enumerate(V.CANONICAL_M_PI)],
            "output_pairs": [[0, 0]],
        },
    }
    with pytest.raises(V.VerificationError, match="Eq. \\(2d\\) violation"):
        V.verify_certificate(c)


def test_reject_wrong_expected_rank() -> None:
    c = _load("C09_ldlt_j_minus_q_b22.json")
    c["payload"]["expected_rank"] = 22
    with pytest.raises(V.VerificationError, match="Rank mismatch"):
        V.verify_certificate(c)


def test_reject_coherence_above_lemma5_bound() -> None:
    c = _load("C15_lemma5_near_tight_fidelity.json")
    c["payload"]["coherence_K"] = [9, 50]  # 0.18 > sqrt(51)/40 ~ 0.1785
    with pytest.raises(V.VerificationError, match="Eq. \\(4\\)"):
        V.verify_certificate(c)


def test_reject_invalid_population_split_eq8() -> None:
    c = _load("C15_lemma5_near_tight_fidelity.json")
    c["payload"]["a10"] = [19, 40]  # > a00 = 17/40
    with pytest.raises(V.VerificationError, match="Eq. \\(8\\)"):
        V.verify_certificate(c)


def test_reject_kraus_term_above_bound() -> None:
    c = _load("C16_lemma6_kraus_sum_and_werner_proj.json")
    c["payload"]["kraus_terms"][0]["K"] = [1, 4]
    with pytest.raises(V.VerificationError, match="4\\*K\\^2 <= s\\*r"):
        V.verify_certificate(c)


def test_reject_directory_and_oversized_file(tmp_path: pathlib.Path) -> None:
    with pytest.raises(V.VerificationError, match="regular file"):
        V.verify_file(tmp_path)
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (V.MAX_JSON_BYTES + 10))
    with pytest.raises(V.VerificationError, match="size"):
        V.verify_file(big)


def test_reject_unknown_mode_and_schema() -> None:
    bad = copy.deepcopy(_load("C01_werner_d8_local_maps_n1.json"))
    bad["schema_version"] = "WRONG-1.0"
    with pytest.raises(V.VerificationError, match="schema_version"):
        V.verify_certificate(bad)
    bad["schema_version"] = V.SCHEMA_VERSION
    bad["mode"] = "bogus_mode"
    with pytest.raises(V.VerificationError, match="Unknown verification mode"):
        V.verify_certificate(bad)


def test_reject_trivial_q_equals_j_in_full_kernel_audit() -> None:
    # Construct m_pi so that 40*Q == 40*J identically (Eq. 2d holds trivially, but ker(J-Q) has dim 4096 != 64!)
    m_map = {
        (0, 1, 2, 3): 3600,
        (0, 3, 2, 1): 7400,
        (2, 1, 0, 3): -2160,
        (2, 3, 0, 1): -4440,
    }
    m_triv = [m_map.get(pi, 0) for pi in V.CANONICAL_PERMS]
    cert = {
        "schema_version": V.SCHEMA_VERSION,
        "cert_id": "BAD-TRIVIAL-Q-EQ-J",
        "mode": "kernel_and_tensor_positivity",
        "payload": {
            "submode": "eq2d_kernel_audit",
            "m_pi": m_triv,
            "check_all_4096_x_64": True,
        },
    }
    with pytest.raises(V.VerificationError, match="kernel dimension mismatch"):
        V.verify_certificate(cert)


def test_reject_non_bool_flags() -> None:
    c1 = _load("C01_werner_d8_local_maps_n1.json")
    c1["payload"]["verify_explicit_matrix"] = "yes"
    with pytest.raises(V.VerificationError, match="Expected boolean"):
        V.verify_certificate(c1)
    c2 = _load("C13_eq2d_full_kernel_4096x64.json")
    c2["payload"]["check_all_4096_x_64"] = 1
    with pytest.raises(V.VerificationError, match="Expected boolean"):
        V.verify_certificate(c2)
