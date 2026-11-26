# NPT-BOUND-ENT-CERT-1.0

Independent zero-floating-point exact rational $LDL^T$ and constructive Lean 4.35.0 companion verification suite for Islam Faisal's *"Bound Entanglement with Negative Partial Transpose Exists"* (`arXiv:2611.34921v1`, November 25, 2026), resolving the 28-year-old NPT bound entanglement conjecture via the explicit Werner state $\rho = (23I - 3\,\mathrm{SWAP})/1448$ on $\mathbb{C}^8 \otimes \mathbb{C}^8$.

## Key Verified Results
- **Constructive Lean 4.35.0 kernel (`lean/NptBoundEntCert.lean`):** 18/18 theorems built with zero `sorry`, zero custom axioms, zero `Classical.choice`, and zero warnings.
- **Exact Rational $LDL^T$ Audit of All 15 Symmetry Blocks:** Every one of the 5 Table I block orbits (`B1, B3, B6, B22, B42`) across all 3 operators ($40(J+Q)$, $40(J-Q)$, $40Q^{\Gamma_{\mathrm{in}}}$) is verified over exact $\mathbb{Q}$. Beyond Appendix A, we establish the exact full-space ranks: $\mathrm{rank}(J+Q)=4096$ (strictly positive definite), $\mathrm{rank}(Q^{\Gamma_{\mathrm{in}}})=4096$ (strictly positive definite), and $\mathrm{rank}(J-Q)=4032$ with $\dim\ker(J-Q) = 8\cdot 1 + 28\cdot 2 = 64 = \dim\mathrm{im}(|u\rangle\otimes I)$.
- **Exhaustive Eq. (2d) Audit (`C13`):** All $4096 \times 64 = 262{,}144$ entries of $40(J-Q)(|u\rangle\otimes I)$ vanish identically over $\mathbb{Z}$.
- **Zero-Float Verifier (`src/npt_bound_ent_verifier.py`):** 4 modes, 16 canonical JSON certificates (`C01`–`C16`), and 49 pytest unit/forgery/AST/15-block tests.

## Reproduction
```bash
(cd lean && lake build)
python -m src.npt_bound_ent_verifier certificates
pytest -q
```

## Licenses
- Code, Lean 4 proofs, scripts, and certificates: **MIT** (`LICENSE-CODE`)
- Manuscript and figures: **CC-BY-4.0** (`LICENSE-DOCS`)
