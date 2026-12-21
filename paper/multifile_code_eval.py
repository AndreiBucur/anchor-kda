"""MultiFile-Dep-16K: 0%-overlap held-out Python cross-file dependency benchmark.

Built strictly from held-out validation Python documents (`val_code.bin`) screened with
our exhaustive stride-1 129-token matcher against `train.bin` (`paper/exact_overlap.py`)
so zero source files overlap the training archive.

Two non-saturated long-context coding tasks across 4K, 8K, 16K (depths 0.1, 0.5, 0.9):
  1. `cross_file_symbol` (exact symbol completion + Swapped-Def counterfactual):
     Places a real held-out Python definition file (`# file: defs/<mod>.py`) at target
     depth inside real held-out distractor Python files, followed by a real caller
     context (`# file: app/main.py`) ending right before calling that function.
     Measures greedy exact first-token & full-symbol accuracy, symbol NLL, AND the
     counterfactual delta when replacing the distant definition file with an unrelated
     held-out file (isolating true distant cross-file lookup from local syntax!).
  2. `cross_file_patch4` (4-way cross-file bug-patch choice, chance = 25%):
     Places a real held-out definition file establishing a function name + parameter
     contract at target depth inside distractor files, then scores 4 syntactically valid
     1-line patch completions (1 matching the distant definition, 3 plausible wrong-symbol
     distractors drawn from other held-out definitions). Reports raw & length-normalized
     accuracy, exact Clopper-Pearson 95% CIs, and per-case binary hit vectors for McNemar.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from paper.exact_overlap import match_offsets
from paper.level1_eval import clopper_pearson_ci95

EOT_ID = 50256
OVERLAP_WIDTH = 129


@dataclass
class HeldOutDef:
    doc_index: int
    func_name: str
    params: str
    def_snippet: str
    caller_prefix: str
    tokens_sha256: str


@dataclass
class SymbolCase:
    case_id: int
    seq_len: int
    depth: float
    func_name: str
    prompt_ids: list[int]
    swapped_prompt_ids: list[int]
    target_ids: list[int]


@dataclass
class Patch4Case:
    case_id: int
    seq_len: int
    depth: float
    correct_idx: int
    func_name: str
    prefix_ids: list[int]
    option_ids: list[list[int]]


def _extract_clean_val_docs(
    val_code_bin: Path,
    train_bin: Path | None = None,
    *,
    min_tokens: int = 180,
    max_tokens: int = 5000,
) -> list[tuple[int, np.ndarray]]:
    """Extract held-out Python documents with 0 exact 129-token matches in train_bin."""
    arr = np.memmap(val_code_bin, dtype=np.uint16, mode="r")
    eots = np.flatnonzero(arr == EOT_ID)
    starts = np.concatenate([[0], eots + 1])
    ends = np.concatenate([eots, [len(arr)]])

    cands: list[tuple[int, np.ndarray]] = []
    for idx, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        if min_tokens <= (e - s) <= max_tokens:
            seg = arr[s:e].copy()
            if not np.any(seg == EOT_ID):
                cands.append((idx, seg))

    if train_bin is None or not cands:
        return cands

    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    offsets_list = match_offsets(train_arr, [seg for _, seg in cands], OVERLAP_WIDTH)
    clean = [
        (idx, seg)
        for (idx, seg), offs in zip(cands, offsets_list)
        if not np.any(offs >= 0)
    ]
    return clean


def _split_ast_lines(text: str) -> list[str]:
    """Split lines identically to Python's AST lexer (only \\r\\n, \\n, \\r — not \\x0c/\\u2028)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = i
        while j < n and text[j] not in ("\n", "\r"):
            j += 1
        if j < n:
            if text[j] == "\r" and j + 1 < n and text[j + 1] == "\n":
                j += 2
            else:
                j += 1
        out.append(text[i:j])
        i = j
    return out


def _utf8_byte_col_to_char_col(line: str, byte_col: int) -> int:
    """Convert Python AST UTF-8 byte `col_offset` to Python `str` character offset."""
    raw = line.encode("utf-8")
    return len(raw[:byte_col].decode("utf-8", errors="ignore"))


def _split_bpe_boundary(prefix: str, target: str, enc: tiktoken.Encoding) -> tuple[str, str] | None:
    """Split `prefix` + `target` so `encode_ordinary(body) + encode_ordinary(sfx) == encode_ordinary(prefix + target)`."""
    if prefix.endswith(" "):
        body, lead = prefix[:-1], " "
    else:
        body, lead = prefix, ""
    sfx = lead + target
    if enc.encode_ordinary(body + sfx) == enc.encode_ordinary(body) + enc.encode_ordinary(sfx):
        return body, sfx
    return None


def extract_heldout_defs(
    clean_docs: Sequence[tuple[int, np.ndarray]],
    enc: tiktoken.Encoding,
) -> tuple[list[HeldOutDef], list[list[int]]]:
    """Extract syntactically valid Python 3 (def, non-recursive standalone call) pairs via AST."""
    defs: list[HeldOutDef] = []
    distractors: list[list[int]] = []
    seen_names: set[str] = set()

    for doc_idx, seg in clean_docs:
        tok_list = seg.tolist()
        text = enc.decode(tok_list)
        matched_any = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
        except SyntaxError:
            if len(tok_list) >= 250:
                distractors.append(tok_list)
            continue

        lines = _split_ast_lines(text)
        # Precompute character offsets of each 1-based line start
        line_starts = [0]
        for ln in lines:
            line_starts.append(line_starts[-1] + len(ln))

        top_nodes = list(tree.body)
        for ni, node in enumerate(top_nodes):
            if not isinstance(node, ast.FunctionDef) or node.end_lineno is None:
                continue
            fname = node.name
            if fname.startswith("_") or not (6 <= len(fname) <= 28) or fname in seen_names:
                continue
            n_lines = node.end_lineno - node.lineno + 1
            if not (3 <= n_lines <= 28):
                continue

            # Find a genuine standalone call `fname(...)` in a LATER top-level node (non-recursive, non-attribute!)
            call_char_pos: int | None = None
            for later in top_nodes[ni + 1 :]:
                for sub in ast.walk(later):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == fname
                    ):
                        line_idx = sub.lineno - 1
                        if 0 <= line_idx < len(lines):
                            char_col = _utf8_byte_col_to_char_col(lines[line_idx], sub.col_offset)
                            pos = line_starts[line_idx] + char_col
                            if text[pos : pos + len(fname) + 1] == f"{fname}(":
                                call_char_pos = pos
                                break
                if call_char_pos is not None:
                    break
            if call_char_pos is None:
                continue

            # Caller prefix must start strictly AFTER the function definition ends (no mid-body leakage!)
            after_def_pos = line_starts[node.end_lineno]
            if call_char_pos <= after_def_pos:
                continue
            ctx_start = max(after_def_pos, call_char_pos - 450)
            nl = text.find("\n", ctx_start, call_char_pos)
            if nl != -1 and call_char_pos - nl >= 40:
                ctx_start = nl + 1
            caller_prefix = text[ctx_start:call_char_pos]
            if fname in caller_prefix or len(caller_prefix.strip()) < 30:
                continue

            # Verify exact GPT-2 BPE boundary on both `caller_prefix + fname` and `caller_prefix + fname + "("`
            caller_hdr = f"\n# file: app/caller_{doc_idx}.py\n{caller_prefix}"
            if (
                _split_bpe_boundary(caller_hdr, fname, enc) is None
                or _split_bpe_boundary(caller_hdr, fname + "(", enc) is None
            ):
                continue

            def_snippet = "".join(lines[node.lineno - 1 : node.end_lineno]).rstrip() + "\n"
            # Verify the extracted function snippet parses standalone as valid Python 3
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(def_snippet)
            except SyntaxError:
                continue

            params = ast.unparse(node.args) if hasattr(ast, "unparse") else ""
            seen_names.add(fname)
            defs.append(
                HeldOutDef(
                    doc_index=doc_idx,
                    func_name=fname,
                    params=params,
                    def_snippet=def_snippet,
                    caller_prefix=caller_prefix,
                    tokens_sha256=hashlib.sha256(seg.astype("<u2", copy=False)).hexdigest()[:16],
                )
            )
            matched_any = True
            break

        if not matched_any and len(tok_list) >= 250:
            distractors.append(tok_list)

    if len(distractors) < 20:
        for _, seg in clean_docs:
            if len(seg) >= 250:
                distractors.append(seg.tolist())
    if not distractors:
        distractors = [seg.tolist() for _, seg in clean_docs if len(seg) > 0]
    return defs, distractors


def _pack_with_needle_at_depth(
    needle_ids: list[int],
    caller_ids: list[int],
    distractors: Sequence[list[int]],
    seq_len: int,
    depth: float,
    rng: random.Random,
    *,
    forbidden_names: Sequence[str],
    enc: tiktoken.Encoding,
) -> list[int]:
    """Assemble a `seq_len`-token multi-file Python prompt with `needle_ids` placed at `depth`."""
    budget = seq_len - len(needle_ids) - len(caller_ids)
    if budget < 0:
        raise ValueError(f"Needle+caller ({len(needle_ids)+len(caller_ids)}) exceeds seq_len={seq_len}")
    pre_budget = int(round(budget * depth))
    post_budget = budget - pre_budget

    def fill(n_toks: int) -> list[int]:
        out: list[int] = []
        tries = 0
        while len(out) < n_toks and tries < 500 and distractors:
            tries += 1
            d = distractors[rng.randrange(len(distractors))]
            hdr = enc.encode_ordinary(f"\n# file: lib/mod_{rng.randrange(10000):04d}.py\n")
            chunk = hdr + d
            decoded = enc.decode(chunk)
            if any(name in decoded for name in forbidden_names):
                continue
            out.extend(chunk)
        if len(out) < n_toks:
            # Pad with neutral Python comments if distractor pool is tiny (unit-test fallback)
            pad = enc.encode_ordinary("\n# filler module\npass\n")
            while len(out) < n_toks:
                out.extend(pad)
        return out[:n_toks]

    pre = fill(pre_budget)
    post = fill(post_budget)
    seq = pre + needle_ids + post + caller_ids
    assert len(seq) == seq_len
    return seq


def build_multifile_suite(
    val_code_bin: Path,
    train_bin: Path | None = None,
    *,
    eval_lens: Sequence[int] = (4096, 8192, 16384),
    depths: Sequence[float] = (0.1, 0.5, 0.9),
    n_cases_per_len: int = 27,
    allow_duplicate_defs: bool = False,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Build deterministic 0%-overlap MultiFile-Dep-16K symbol + 4-way patch suites."""
    enc = tiktoken.get_encoding("gpt2")
    clean_docs = _extract_clean_val_docs(val_code_bin, train_bin)
    defs, distractors = extract_heldout_defs(clean_docs, enc)
    if len(defs) < 6:
        raise ValueError(f"Need at least 6 clean held-out definitions, found {len(defs)}")
    effective_n = int(n_cases_per_len) if allow_duplicate_defs else min(int(n_cases_per_len), len(defs))

    rng = random.Random(seed)
    symbol_cases: dict[str, list[SymbolCase]] = {}
    patch4_cases: dict[str, list[Patch4Case]] = {}

    all_bpe_exact = True
    for L in eval_lens:
        s_list: list[SymbolCase] = []
        p_list: list[Patch4Case] = []
        for idx in range(effective_n):
            d = defs[idx % len(defs)]
            swap_d = defs[(idx + 1) % len(defs)]
            for offset in range(1, len(defs)):
                cand_swap = defs[(idx + offset) % len(defs)]
                if d.func_name not in cand_swap.def_snippet:
                    swap_d = cand_swap
                    break
            depth = float(depths[idx % len(depths)])

            needle_txt = f"\n# file: pkg/module_{d.doc_index}.py\n{d.def_snippet}\n"
            swap_txt = f"\n# file: pkg/module_{swap_d.doc_index}.py\n{swap_d.def_snippet}\n"
            # Preserve exact GPT-2 BPE boundaries: when caller_prefix ends with a space
            # (e.g. "res = " or "    "), GPT-2 merges that space into the following identifier.
            if d.caller_prefix.endswith(" "):
                caller_body = d.caller_prefix[:-1]
                lead_space = " "
            else:
                caller_body = d.caller_prefix
                lead_space = ""
            caller_txt = f"\n# file: app/caller_{d.doc_index}.py\n{caller_body}"

            needle_ids = enc.encode_ordinary(needle_txt)
            swap_ids = enc.encode_ordinary(swap_txt)
            caller_ids = enc.encode_ordinary(caller_txt)
            target_ids = enc.encode_ordinary(lead_space + d.func_name)

            # Truncate needle/caller if unusually long for short test lengths
            max_piece = max(64, L // 4)
            needle_ids = needle_ids[:max_piece]
            swap_ids = swap_ids[: len(needle_ids)]
            if len(swap_ids) < len(needle_ids):
                # Pad counterfactual slot with natural held-out distractor tokens (never repeated single-newlines).
                need_pad = len(needle_ids) - len(swap_ids)
                pad_toks: list[int] = []
                pad_tries = 0
                while len(pad_toks) < need_pad and pad_tries < 50 and distractors:
                    pad_tries += 1
                    dist = distractors[(idx + pad_tries) % len(distractors)]
                    if d.func_name not in enc.decode(dist):
                        pad_toks.extend(enc.encode_ordinary("\n# unrelated helper\n") + dist)
                if len(pad_toks) < need_pad:
                    filler = enc.encode_ordinary("\n# unrelated helper\npass\n")
                    while len(pad_toks) < need_pad:
                        pad_toks.extend(filler)
                swap_ids = swap_ids + pad_toks[:need_pad]
            caller_ids = caller_ids[-max_piece:]

            prompt = _pack_with_needle_at_depth(
                needle_ids, caller_ids, distractors, L, depth, rng, forbidden_names=(d.func_name,), enc=enc,
            )
            # Counterfactual: swap ONLY the distant definition tokens, keeping exact same distractors & caller!
            pre_len = int(round((L - len(needle_ids) - len(caller_ids)) * depth))
            swapped = prompt[:pre_len] + swap_ids + prompt[pre_len + len(needle_ids) :]
            assert len(swapped) == L
            s_list.append(
                SymbolCase(
                    case_id=idx,
                    seq_len=L,
                    depth=depth,
                    func_name=d.func_name,
                    prompt_ids=prompt,
                    swapped_prompt_ids=swapped,
                    target_ids=target_ids,
                )
            )

            # 4-way cross-file bug-patch choice: 1 true symbol + 3 BPE-compatible distractors
            patch_prefix_txt = (
                f"\n# file: app/fix_{d.doc_index}.py\n"
                f"# Fix: call the helper defined in pkg/module_{d.doc_index}.py\n"
                f"{caller_body}"
            )
            patch_prefix_ids_full = enc.encode_ordinary(patch_prefix_txt)
            wrong_pool = [
                x for x in defs
                if x.func_name != d.func_name
                and enc.encode_ordinary(patch_prefix_txt + lead_space + x.func_name + "(")
                == patch_prefix_ids_full + enc.encode_ordinary(lead_space + x.func_name + "(")
            ]
            if len(wrong_pool) < 3:
                all_bpe_exact = False
                wrong_pool = [x for x in defs if x.func_name != d.func_name]
            wrongs = rng.sample(wrong_pool, k=3)
            choices = [d.func_name, wrongs[0].func_name, wrongs[1].func_name, wrongs[2].func_name]
            order = list(range(4))
            rng.shuffle(order)
            ordered_choices = [choices[k] for k in order]
            correct_idx = order.index(0)

            patch_caller_ids = patch_prefix_ids_full[-max_piece:]
            prefix = _pack_with_needle_at_depth(
                needle_ids, patch_caller_ids, distractors, L, depth, rng, forbidden_names=choices, enc=enc,
            )
            opt_ids = [enc.encode_ordinary(lead_space + name + "(") for name in ordered_choices]
            p_list.append(
                Patch4Case(
                    case_id=idx,
                    seq_len=L,
                    depth=depth,
                    correct_idx=correct_idx,
                    func_name=d.func_name,
                    prefix_ids=prefix,
                    option_ids=opt_ids,
                )
            )
        symbol_cases[str(L)] = s_list
        patch4_cases[str(L)] = p_list

    return {
        "meta": {
            "n_clean_docs": len(clean_docs),
            "n_clean_defs": len(defs),
            "n_distractors": len(distractors),
            "screened_against_train": train_bin is not None,
            "eval_lens": list(eval_lens),
            "depths": list(depths),
            "n_cases_per_len": effective_n,
            "unique_defs_only": not allow_duplicate_defs,
            "seed": int(seed),
            "bpe_boundary_exact": all_bpe_exact,
            "defs_summary": [asdict(x) for x in defs[:20]],
        },
        "symbol_cases": symbol_cases,
        "patch4_cases": patch4_cases,
    }


def save_multifile_suite(suite: dict[str, Any], path: Path) -> str:
    """Serialize a built MultiFile-Dep-16K suite to JSON and return its SHA-256."""
    payload = {
        "meta": suite["meta"],
        "symbol_cases": {k: [asdict(c) for c in v] for k, v in suite["symbol_cases"].items()},
        "patch4_cases": {k: [asdict(c) for c in v] for k, v in suite["patch4_cases"].items()},
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_multifile_suite(path: Path) -> dict[str, Any]:
    """Load a serialized MultiFile-Dep-16K suite from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "meta": payload["meta"],
        "symbol_cases": {
            k: [SymbolCase(**c) for c in v] for k, v in payload["symbol_cases"].items()
        },
        "patch4_cases": {
            k: [Patch4Case(**c) for c in v] for k, v in payload["patch4_cases"].items()
        },
    }


@torch.no_grad()
def evaluate_multifile_suite(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    suite: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Evaluate any model via `forward_fn(tokens_B_L) -> logits_B_L_V` on MultiFile-Dep-16K."""
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    out: dict[str, Any] = {"cross_file_symbol": {}, "cross_file_patch4": {}}

    # 1. Cross-file symbol completion + counterfactual swapped-def delta
    for ls, cases in suite["symbol_cases"].items():
        if not cases:
            continue
        real_hits, swap_hits = [], []
        real_first_hits, swap_first_hits = [], []
        real_nlls, swap_nlls = [], []
        for c in cases:
            tgt = c.target_ids
            m = len(tgt)
            if m == 0:
                raise ValueError(f"Empty target_ids in symbol case {c.case_id} ({c.func_name})")
            for is_swap, p_ids in ((False, c.prompt_ids), (True, c.swapped_prompt_ids)):
                # Teacher-force all target tokens to get exact sequence greedy match & mean token NLL
                seq = torch.tensor([p_ids + tgt], dtype=torch.long, device=device)
                with amp_ctx:
                    lg = forward_fn(seq[:, :-1])
                pos_lg = lg[0, -m:].float()
                logp = F.log_softmax(pos_lg, dim=-1)
                preds = pos_lg.argmax(dim=-1).tolist()
                exact = int(preds == tgt)
                first = int(preds[0] == tgt[0])
                nll = float(-sum(logp[i, tgt[i]].item() for i in range(m)) / m)
                if is_swap:
                    swap_hits.append(exact)
                    swap_first_hits.append(first)
                    swap_nlls.append(round(nll, 6))
                else:
                    real_hits.append(exact)
                    real_first_hits.append(first)
                    real_nlls.append(round(nll, 6))
                del seq, lg, pos_lg, logp

        n = len(cases)
        r_acc = sum(real_hits) / n
        s_acc = sum(swap_hits) / n
        r_nll = float(np.mean(real_nlls))
        s_nll = float(np.mean(swap_nlls))
        out["cross_file_symbol"][ls] = {
            "n_cases": n,
            "real_exact_hits": sum(real_hits),
            "real_exact_acc": round(r_acc, 6),
            "real_exact_ci95": clopper_pearson_ci95(sum(real_hits), n),
            "real_first_tok_acc": round(sum(real_first_hits) / n, 6),
            "swapped_exact_hits": sum(swap_hits),
            "swapped_exact_acc": round(s_acc, 6),
            "counterfactual_acc_gain": round(r_acc - s_acc, 6),
            "real_mean_nll": round(r_nll, 6),
            "swapped_mean_nll": round(s_nll, 6),
            "counterfactual_nll_gain": round(s_nll - r_nll, 6),
            "real_item_hits": real_hits,
            "real_first_item_hits": real_first_hits,
            "swapped_item_hits": swap_hits,
            "swapped_first_item_hits": swap_first_hits,
            "real_item_nlls": real_nlls,
            "swapped_item_nlls": swap_nlls,
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. 4-way cross-file bug-patch choice (chance = 25%)
    for ls, cases in suite["patch4_cases"].items():
        if not cases:
            continue
        raw_hits, norm_hits = [], []
        raw_margins, norm_margins = [], []
        for c in cases:
            scores_raw, scores_norm = [], []
            for opt in c.option_ids:
                m = len(opt)
                seq = torch.tensor([c.prefix_ids + opt], dtype=torch.long, device=device)
                with amp_ctx:
                    lg = forward_fn(seq[:, :-1])
                pos_lg = lg[0, -m:].float()
                logp = F.log_softmax(pos_lg, dim=-1)
                total_lp = float(sum(logp[i, opt[i]].item() for i in range(m)))
                scores_raw.append(total_lp)
                scores_norm.append(total_lp / max(m, 1))
                del seq, lg, pos_lg, logp
            raw_hits.append(int(int(np.argmax(scores_raw)) == c.correct_idx))
            norm_hits.append(int(int(np.argmax(scores_norm)) == c.correct_idx))
            best_wrong_raw = max(s for j, s in enumerate(scores_raw) if j != c.correct_idx)
            best_wrong_norm = max(s for j, s in enumerate(scores_norm) if j != c.correct_idx)
            raw_margins.append(round(float(scores_raw[c.correct_idx] - best_wrong_raw), 6))
            norm_margins.append(round(float(scores_norm[c.correct_idx] - best_wrong_norm), 6))

        n = len(cases)
        out["cross_file_patch4"][ls] = {
            "n_cases": n,
            "chance": 0.25,
            "raw_hits": sum(raw_hits),
            "raw_acc": round(sum(raw_hits) / n, 6),
            "raw_ci95": clopper_pearson_ci95(sum(raw_hits), n),
            "norm_hits": sum(norm_hits),
            "norm_acc": round(sum(norm_hits) / n, 6),
            "norm_ci95": clopper_pearson_ci95(sum(norm_hits), n),
            "raw_mean_margin": round(float(np.mean(raw_margins)), 6),
            "norm_mean_margin": round(float(np.mean(norm_margins)), 6),
            "raw_item_hits": raw_hits,
            "norm_item_hits": norm_hits,
            "raw_item_margins": raw_margins,
            "norm_item_margins": norm_margins,
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out
