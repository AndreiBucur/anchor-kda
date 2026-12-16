"""Programmatic ground-truth audit (`paper/verify_tables.py`).

Rebuilds Tier A tables from their source data, verifies exact paired tests,
spot-checks historical results in the paper and READMEs and checks checkpoint hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load(rel: str) -> dict[str, Any]:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def _by_tag(models: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {m["tag"]: m for m in models}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify AnchorKDA paper tables, McNemar tests, and local checkpoints.")
    parser.add_argument(
        "--require-checkpoints",
        action="store_true",
        help="Fail if the five gitignored 1B-1.5B .pt checkpoints are not present locally.",
    )
    args = parser.parse_args(argv)

    s2 = _by_tag(_load("rung2_gpu/stage2_ablation_results.json")["models"])
    s2_nohh = _load("rung2_gpu/stage2_nohh_results.json")["models"][0]
    s3 = _by_tag(_load("rung2_gpu/stage3_chinchilla_results.json")["models"])
    s4 = _by_tag(_load("rung2_gpu/stage4_scaling_results.json")["models"])
    s5 = _by_tag(_load("rung2_gpu/stage5_qwen_anchor_results.json")["models"])
    tier_a = _load("paper/tier_a_results.json")
    cont200 = _load("paper/continuation_results.json")
    optb = _load("paper/option_b_results.json")
    decode_cuda = _load("paper/decode_bench_cuda.json")
    decode_mps = _load("paper/decode_bench.json")
    mech = _load("paper/mechanism_analysis.json")
    geom = _load("paper/geometry_check.json")

    docs = {
        "tex": (REPO / "paper/anchor_kda.tex").read_text(encoding="utf-8"),
        "readme": (REPO / "README.md").read_text(encoding="utf-8"),
        "paper_readme": (REPO / "paper/README.md").read_text(encoding="utf-8"),
    }

    checks: list[tuple[str, str, str]] = []

    # 1. Tables 1 & 2 (Code 1K/4K/8K/16K, Eng 8K, HellaSwag acc_norm, LAMBADA 500)
    for tag in ("kimi_kda_s42", "kimi_kda_s137", "nexus7_s42", "nexus7_s137"):
        m = s3[tag]
        ge = m["gold_eval"]
        for L in ("1024", "4096", "8192", "16384"):
            checks.append((f"{tag} code@{L}", f"{ge['code_bpb'][L]['val_bpb']:.4f}", "tex"))
        checks.append((f"{tag} eng@8192", f"{ge['eng_bpb']['8192']['val_bpb']:.4f}", "tex"))
        hs = f"{ge['public_benchmarks']['hellaswag']['acc_norm'] * 100:.1f}"
        lam = f"{ge['public_benchmarks']['lambada_openai']['exact_acc'] * 100:.1f}"
        for dname in ("tex", "readme", "paper_readme"):
            checks.append((f"{tag} HellaSwag acc_norm", hs, dname))
            checks.append((f"{tag} LAMBADA500 acc", lam, dname))

    for tag in ("qwen_gdn_s42", "transformer_s42"):
        ge = s3[tag]["gold_eval"]
        for L in ("1024", "8192", "16384"):
            checks.append((f"{tag} code@{L}", f"{ge['code_bpb'][L]['val_bpb']:.4f}", "tex"))
        checks.append((f"{tag} eng@8192", f"{ge['eng_bpb']['8192']['val_bpb']:.4f}", "tex"))

    for tag in ("a1_20m_kimi", "a2_20m_nexus7", "b1_68m_adamw_kimi", "b2_68m_adamw_nexus7", "c1_150m_kimi", "c2_150m_nexus7"):
        ge = s4[tag]["gold_eval"]
        for L in ("1024", "4096", "8192", "16384"):
            checks.append((f"{tag} code@{L}", f"{ge['code_bpb'][L]['val_bpb']:.4f}", "tex"))
        checks.append((f"{tag} eng@8192", f"{ge['eng_bpb']['8192']['val_bpb']:.4f}", "tex"))
        hs = f"{ge['public_benchmarks']['hellaswag']['acc_norm'] * 100:.1f}"
        checks.append((f"{tag} HellaSwag acc_norm", hs, "tex"))

    ge5 = s5["anchor_gdn_s42"]["gold_eval"]
    for L in ("1024", "8192", "16384"):
        checks.append((f"anchor_gdn_s42 code@{L}", f"{ge5['code_bpb'][L]['val_bpb']:.4f}", "tex"))
    checks.append(("anchor_gdn_s42 eng@8192", f"{ge5['eng_bpb']['8192']['val_bpb']:.4f}", "tex"))

    # 2. Table 3 (Stage 2 + NoHH)
    for tag in ("01_kimi_lr1x", "02_plus_hh", "03_plus_hh_v0", "04_nexus7_clean", "05_nexus7_full", "06_kimi_lr05x", "07_kimi_lr15x"):
        checks.append((f"{tag} code@16384", f"{s2[tag]['gold_eval']['code_bpb']['16384']['val_bpb']:.4f}", "tex"))
    checks.append(("08_nohh code@16384", f"{s2_nohh['gold_eval']['code_bpb']['16384']['val_bpb']:.4f}", "tex"))

    # Exact, ordered comparison catches swapped cells and numbers repeated elsewhere.
    try:
        from paper.tier_tables import refresh
    except ModuleNotFoundError:
        from tier_tables import refresh
    from scipy.stats import binomtest
    if refresh(docs["tex"], tier_a) != docs["tex"]:
        raise SystemExit("Tier A tables differ from generated rows. Run paper/tier_tables.py --write.")
    for name, result in tier_a["a6_lambada"]["pairs"].items():
        test = result["paired_acc_diff"]
        wins = test["a_only_wins"]
        total = wins + test["b_only_wins"]
        exact = binomtest(wins, total).pvalue if total else 1.
        if total != test["discordant"] or abs(exact - test["mcnemar_p"]) > 1e-10 * exact:
            raise SystemExit(f"Invalid McNemar p-value: {name}")
        for doc in ("readme", "paper_readme"):
            checks.append((name + " exact p", f"{exact:.2e}", doc))
        mantissa, exponent = f"{exact:.2e}".split("e")
        checks.append((name + " exact p", mantissa + r" \times 10^{" + str(int(exponent)) + "}", "tex"))

    n_a6 = tier_a["a6_lambada"]["n_items"]
    for pname in ("68m_s137", "164m_s42"):
        a6 = tier_a["a6_lambada"]["pairs"][pname]
        for dname in ("tex", "readme", "paper_readme"):
            checks.append((f"A6 {pname} anchor acc", f"{a6['anchor']['hits'] / n_a6 * 100:.2f}", dname))
            checks.append((f"A6 {pname} kimi acc", f"{a6['kimi']['hits'] / n_a6 * 100:.2f}", dname))

    # 3b. Tables 7 & 8 (3-seed x 5-arm matched-init 200M study, 40M ReLU control, 16 branch switches)
    for arm_name in ("baseline", "detached", "static", "half_tanh", "signed"):
        row = optb["main_200m_3seed"][arm_name]
        for sd in ("42", "137", "2026"):
            checks.append((f"200M {arm_name} s{sd}", f"{row['seeds'][sd]['mean']:.5f}", "tex"))
        mean_val = f"{row['mean_3seed']:.5f}"
        for dname in ("tex", "readme", "paper_readme"):
            checks.append((f"200M {arm_name} 3-seed mean", mean_val, dname))
    for arm_name in ("baseline", "detached", "static", "half_tanh", "rectified", "signed"):
        val40 = f"{optb['relu_40m_2seed'][arm_name]['mean_2seed']:.5f}"
        checks.append((f"40M {arm_name} 2-seed mean", val40, "tex"))
    for sw_key, sw_row in cont200["switches"].items():
        checks.append((f"200M {sw_key}", f"{sw_row['primary']:+.6f}", "tex"))

    # 3c. Table 9 (NVIDIA RTX 4090 CUDA bf16 + Apple M1 MPS FP16 decode benchmark on saved 68M/164M checkpoints)
    def _fmt_tok(x: float) -> str:
        s = f"{x:,.1f}"
        return s.replace(",", "{,}")

    for scale, pair in decode_cuda["pairs"].items():
        for role in ("kimi", "anchor"):
            entry = pair[role]
            for ctx in ("1024", "16384"):
                for mode in ("eager", "fused_0byte", "fused_absorbed"):
                    val = _fmt_tok(entry["by_batch"]["1"][ctx][mode]["median_tok_per_s"])
                    checks.append((f"CUDA B=1 {scale} {role} {ctx} {mode}", val, "tex"))
            for ctx in ("1024", "4096", "8192", "16384"):
                for mode in ("eager", "fused_0byte", "fused_absorbed"):
                    val = _fmt_tok(entry["by_batch"]["16"][ctx][mode]["median_tok_per_s"])
                    checks.append((f"CUDA B=16 {scale} {role} {ctx} {mode}", val, "tex"))
            checks.append((f"CUDA {scale} {role} sha8", entry["sha256_prefix"][:8], "tex"))
    for scale in ("68M (s137)", "164M (s42)"):
        mps_a = decode_mps["pairs"][scale]["anchor"]["horizons"]["16384"]
        checks.append((f"MPS {scale} anchor eager 16K", f"{mps_a['eager']['median_tok_per_s']:.2f}", "tex"))
        checks.append((f"MPS {scale} anchor absorbed 16K", f"{mps_a['fused_absorbed']['median_tok_per_s']:.2f}", "tex"))

    # 3d. Section 3.3 & Section 9 (step-0 beta>1 init fractions, mechanism traces, and geometry_check.json)
    init_b = mech["init_beta_gt_1_frac"]
    for k in ("anchor_kda_20m", "anchor_kda_68m", "anchor_kda_164m", "anchor_gdn_68m"):
        pct = f"{init_b[k] * 100:.2f}"
        checks.append((f"init beta>1 {k}", pct, "tex"))
        checks.append((f"init beta>1 {k}", pct, "paper_readme"))
    g12 = geom["models"]["anchor_164m_s42"]["mean"]["12"]
    checks.append(("geom 164M L12 cross_term", f"{g12['cross_term']:.3f}", "tex"))
    checks.append(("geom 164M L12 energy_ratio", f"{g12['energy_ratio']:.3f}", "tex"))

    # 4. Verify intact checkpoint SHA-256 hashes on disk & printed prefixes in tex
    expected_ckpts = {
        "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt": "df11a74ae5566d1cc757f1661b7d5c72aa66556ce6b4cd7f333997959e0c132f",
        "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt": "8190d5dcbcd9963b34e73b32df093a7416ab144e42e94fbb8e149747d2fecf44",
        "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt": "d9b29ac799698663b0a158e1cac5a1ebb22c0f33de3ba7a0bedc7e08291cb009",
        "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt": "fa773daa0f1c3ce29cc0692a35203434cda8e4a1ac93bb05d5e604c21e11afa3",
        "rung2_gpu/stage5_ckpts/anchor_gdn_s42_final.pt": "83ad9a6d9c3e2109867fedb2d682bc7f086af2d3648189ae3d1aa9df5a055279",
    }
    for rel, full_sha in expected_ckpts.items():
        checks.append((f"ckpt sha12 {Path(rel).name}", full_sha[:12], "tex"))
    bad_ckpts = []
    missing_ckpts = []
    verified_ckpts = 0
    for rel, pref in expected_ckpts.items():
        p = REPO / rel
        if not p.exists():
            missing_ckpts.append(rel)
        else:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if sha != pref:
                bad_ckpts.append((rel, f"got {sha} != {pref}"))
            else:
                verified_ckpts += 1

    missing = []
    for lbl, sub, dname in checks:
        hay = docs[dname]
        if sub not in hay:
            # Handle Unicode minus in markdown docs vs ASCII hyphen in formatted numbers
            alt = sub.replace("-", "−") if sub.startswith("-") else sub
            if alt not in hay:
                missing.append((lbl, sub, dname))

    if bad_ckpts:
        print(f"[FAIL] Checkpoint SHA-256 mismatch: {bad_ckpts}")
        sys.exit(1)
    if missing_ckpts and args.require_checkpoints:
        print(f"[FAIL] Required checkpoints missing on disk: {missing_ckpts}")
        sys.exit(1)
    if missing:
        print(f"[FAIL] {len(missing)}/{len(checks)} values missing:")
        for lbl, sub, dname in missing:
            print(f"  MISSING ({dname}): {lbl:34s} -> {sub}")
        sys.exit(1)

    print(f"[PASS] Tier A tables match generated rows. Exact McNemar tests and {len(checks)} numeric spot checks passed.")
    if verified_ckpts == len(expected_ckpts):
        print(f"[PASS] Verified ALL {verified_ckpts}/{len(expected_ckpts)} checkpoint SHA-256 hashes on disk.")
    else:
        print(
            f"[INFO] Verified {verified_ckpts}/{len(expected_ckpts)} local checkpoints on disk "
            f"({len(missing_ckpts)} absent — large .pt checkpoints are excluded from Git; "
            f"pass --require-checkpoints to enforce)."
        )


if __name__ == "__main__":
    main()
