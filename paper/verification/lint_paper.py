"""Automated publication-quality linter for paper/anchor_kda.tex and references.bib.

Complements paper/verify_tables.py (numerical accuracy) by catching structural,
bibliographic, disclosure, clarity, LaTeX-build, and rendered-PDF regressions
before sharing or submitting a revision.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"

CONFERENCE_VENUES = (
    "ICLR", "NeurIPS", "ICML", "ACL", "EMNLP", "NAACL", "COLM",
    "TMLR", "Transactions on Machine Learning Research", "AAAI", "EUSIPCO",
)
VENUE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(v) for v in CONFERENCE_VENUES) + r")\b"
)
PURE_ARXIV_RE = re.compile(r"^arXiv preprint arXiv:\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)
BANNED_ABSTRACT_PHRASES = (
    "at fixed weights",
    "training ages",
    "short branches",
)


def _strip_comments(tex: str) -> str:
    """Remove unescaped TeX comments while preserving escaped `\\%` and linebreaks `\\\\%`."""
    return re.sub(r"(?<!\\)((?:\\\\)*)%[^\n]*", r"\1", tex)


def parse_bib(bib_text: str) -> dict[str, dict[str, str]]:
    """Parse a standard BibTeX file into {key: {'_type': ..., field: value}}."""
    entries: dict[str, dict[str, str]] = {}
    i, n = 0, len(bib_text)
    while i < n:
        at = bib_text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib_text[at:])
        if not m:
            i = at + 1
            continue
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        if entry_type in ("comment", "preamble", "string"):
            i = at + m.end()
            continue
        if key in entries:
            raise ValueError(f"Duplicate BibTeX key: {key}")
        pos = at + m.end()
        depth = 1
        start_body = pos
        while pos < n and depth > 0:
            ch = bib_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            raise ValueError(f"Unclosed BibTeX entry: {key}")
        body = bib_text[start_body:pos - 1]
        fields: dict[str, str] = {"_type": entry_type}
        j, mlen = 0, len(body)
        while j < mlen:
            fm = re.match(r"\s*([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*", body[j:])
            if not fm:
                j += 1
                continue
            fname = fm.group(1).lower()
            j += fm.end()
            if j >= mlen:
                break
            if body[j] == "{":
                fdepth = 1
                j += 1
                vstart = j
                while j < mlen and fdepth > 0:
                    if body[j] == "{":
                        fdepth += 1
                    elif body[j] == "}":
                        fdepth -= 1
                    j += 1
                val = body[vstart:j - 1]
            elif body[j] == '"':
                j += 1
                vstart = j
                qdepth = 0
                while j < mlen:
                    ch = body[j]
                    if ch == "{":
                        qdepth += 1
                    elif ch == "}" and qdepth > 0:
                        qdepth -= 1
                    elif ch == '"' and qdepth == 0:
                        break
                    j += 1
                val = body[vstart:j]
                j += 1
            else:
                vstart = j
                while j < mlen and body[j] not in ",\n\r":
                    j += 1
                val = body[vstart:j].strip()
            fields[fname] = " ".join(val.split())
            while j < mlen and body[j] in " \t\r\n,":
                j += 1
        entries[key] = fields
        i = pos
    return entries


def check_bibliography(tex: str, bib_text: str) -> list[str]:
    """Validate BibTeX discipline, citation resolution, and venue formatting."""
    errors: list[str] = []
    clean = _strip_comments(tex)

    if r"\begin{thebibliography}" in clean:
        errors.append("Found hand-written \\begin{thebibliography}; use BibTeX (\\bibliography{references}).")
    if not re.search(r"\\usepackage(?:\[[^\]]*\])?\{natbib\}", clean):
        errors.append("Missing \\usepackage{natbib} for standard conference citations.")
    if not re.search(r"\\bibliographystyle\{[^}]+\}", clean):
        errors.append("Missing \\bibliographystyle{...} command.")
    if r"\bibliography{references}" not in clean:
        errors.append("Missing \\bibliography{references} command.")
    if r"\bibliography{references}" in clean and r"\appendix" in clean:
        if clean.index(r"\bibliography{references}") > clean.index(r"\appendix"):
            errors.append("\\bibliography{references} should appear before \\appendix (standard conference layout).")

    # Detect doubled author names before parenthetical citations (e.g., "Liu et al.~\citep[Sec. 2]{...}").
    for match in re.finditer(
        r"et\s+al\.?(?:~|\s)+\\(?:cite|Cite)(?:p|alt|alp)?\*?(?:\[[^\]]*\])*\{[^}]+\}",
        clean,
    ):
        errors.append(f"Doubled author citation in TeX (use \\citet instead): {match.group(0)!r}")

    cited: set[str] = set()
    cite_re = re.compile(
        r"\\(?:(?:cite|Cite)(?:p|t|alt|alp|author|year|yearpar)?|nocite)\*?(?:\[[^\]]*\])*\{([^}]+)\}"
    )
    for match in cite_re.finditer(clean):
        for key in match.group(1).split(","):
            key = key.strip()
            if key and key != "*":
                cited.add(key)

    try:
        entries = parse_bib(bib_text)
    except ValueError as exc:
        return errors + [str(exc)]

    missing = sorted(cited - set(entries))
    unused = sorted(set(entries) - cited)
    if missing:
        errors.append(f"Undefined citations not in references.bib: {missing}")
    if unused:
        errors.append(f"Uncited entries in references.bib: {unused}")

    for key, fields in sorted(entries.items()):
        etype = fields["_type"]
        for req in ("author", "title", "year"):
            if not fields.get(req):
                errors.append(f"{key}: missing required field '{req}'")
        if etype == "inproceedings" and not fields.get("booktitle"):
            errors.append(f"{key}: @inproceedings missing 'booktitle'")
        if etype == "article" and not fields.get("journal"):
            errors.append(f"{key}: @article missing 'journal'")

        author = fields.get("author", "")
        if re.search(r"\bet\s+al\.?\b", author, re.IGNORECASE):
            errors.append(f"{key}: lazy 'et al.' in BibTeX author field ({author!r})")

        journal = fields.get("journal", "")
        booktitle = fields.get("booktitle", "")
        venue = booktitle or journal
        is_pure_arxiv = etype == "article" and bool(PURE_ARXIV_RE.match(journal))
        is_published_venue = etype == "inproceedings" or (etype == "article" and not is_pure_arxiv)

        if is_published_venue:
            for fname in ("booktitle", "journal", "note", "title", "howpublished", "eprint"):
                val = fields.get(fname, "")
                if re.search(r"\barxiv\b", val, re.IGNORECASE):
                    errors.append(
                        f"{key}: published venue entry mixes arXiv into '{fname}': {val!r}"
                    )
            if re.search(r"https?://", venue):
                errors.append(f"{key}: raw URL embedded inside venue field: {venue!r}")
        elif is_pure_arxiv:
            for fname in ("journal", "note"):
                val = fields.get(fname, "")
                if VENUE_RE.search(val):
                    errors.append(
                        f"{key}: arXiv preprint entry mixes conference/journal venue into '{fname}': {val!r}"
                    )

        title = fields.get("title", "")
        if re.search(r"\?\s+[A-Z]", title):
            errors.append(
                f"{key}: word after '?' in title should be brace-protected against BibTeX lowercasing: {title!r}"
            )

    return errors


def check_abstract(tex: str) -> list[str]:
    """Check abstract clarity, length, and explicit computational-graph phrasing."""
    errors: list[str] = []
    clean = _strip_comments(tex)
    matches = re.findall(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", clean, re.DOTALL)
    if len(matches) != 1:
        return [f"Expected exactly one abstract, found {len(matches)}"]
    abstract = " ".join(matches[0].split())
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", abstract)
    if not (130 <= len(words) <= 280):
        errors.append(f"Abstract word count {len(words)} outside target range [130, 280]")
    lower = abstract.lower()
    for phrase in BANNED_ABSTRACT_PHRASES:
        if phrase in lower:
            errors.append(f"Ambiguous shorthand phrase in abstract: {phrase!r}")
    if "detach" in lower and "computational graph" not in lower:
        errors.append("Abstract mentions detaching without stating 'computational graph'.")
    if "stop-gradient" not in lower:
        errors.append("Abstract should explicitly name the 'stop-gradient' control.")
    if "skip connection" not in lower:
        errors.append("Abstract should explicitly describe the cross-layer 'skip connection'.")
    return errors


def check_disclosures(tex: str) -> list[str]:
    """Ensure AI disclosure and reproducibility are dedicated pre-reference sections."""
    errors: list[str] = []
    clean = _strip_comments(tex)

    if re.search(r"\\paragraph\{Use of AI assistance\.?\}", clean):
        errors.append("AI assistance note is still a \\paragraph inside the conclusion; use a dedicated section.")

    repro_m = re.search(r"\\section\*\{Reproducibility and code availability\}", clean, re.IGNORECASE)
    ai_m = re.search(r"\\section\*\{Disclosure of AI assistance\}", clean, re.IGNORECASE)
    concl_m = re.search(r"\\section\{[^}]*(?:conclusion|limitations)[^}]*\}", clean, re.IGNORECASE)
    bib_m = re.search(r"\\bibliography\{references\}", clean)

    if not repro_m:
        errors.append("Missing dedicated \\section*{Reproducibility and code availability}.")
    if not ai_m:
        errors.append("Missing dedicated \\section*{Disclosure of AI assistance}.")
    if not concl_m:
        errors.append("Missing numbered Conclusion/Limitations section before disclosures.")
    if concl_m and repro_m and ai_m and bib_m:
        if not (concl_m.start() < repro_m.start() < ai_m.start() < bib_m.start()):
            errors.append(
                "Expected ordering: Conclusion -> Reproducibility and Code Availability -> "
                "Disclosure of AI Assistance -> References."
            )

    if ai_m:
        rest = clean[ai_m.end():]
        next_boundary = re.search(r"\\(?:section\*?|bibliography|appendix|end\{document\})", rest)
        block = rest[:next_boundary.start()] if next_boundary else rest
        lower = block.lower()
        has_tech = bool(re.search(r"\\paragraph\{[^}]*technical", lower))
        has_text = bool(re.search(r"\\paragraph\{[^}]*(writing|editing|manuscript)", lower))
        if not (has_tech and has_text):
            errors.append(
                "Disclosure of AI Assistance must separate technical/engineering work from writing/editing "
                "using distinct \\paragraph blocks."
            )
        if "responsibility" not in lower:
            errors.append("Disclosure of AI Assistance should explicitly state author responsibility.")

    return errors


def check_build_logs(log_text: str, blg_text: str, bbl_text: str) -> list[str]:
    """Fail on LaTeX/BibTeX warnings, undefined refs, bad casing, or large overfull boxes."""
    errors: list[str] = []

    for pat, label in (
        (r"^! ", "Fatal TeX error in LaTeX log"),
        (r"Undefined control sequence", "Undefined control sequence in LaTeX log"),
        (r"(?:LaTeX|Package natbib) Warning: Citation .+ undefined", "Undefined citation in LaTeX log"),
        (r"LaTeX Warning: Reference .+ undefined", "Undefined reference in LaTeX log"),
        (r"(?:LaTeX|Package natbib) Warning: There were undefined (?:citations|references)", "Undefined citations/references summary"),
        (r"Label .* multiply defined", "Multiply-defined LaTeX label"),
        (r"Missing character:", "Missing character glyph in LaTeX log"),
        (r"Overfull \\vbox", "Overfull \\vbox in LaTeX log"),
        (r"Float too large", "Float too large for page in LaTeX log"),
        (r"Package hyperref Warning:", "hyperref warning in LaTeX log"),
    ):
        if re.search(pat, log_text, re.MULTILINE):
            errors.append(label)

    for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text):
        pts = float(m.group(1))
        if pts > 5.0:
            errors.append(f"Overfull \\hbox ({pts:.2f}pt too wide) exceeds 5.0pt limit")

    for line in blg_text.splitlines():
        if re.search(r"Warning--|error message", line, re.IGNORECASE):
            errors.append(f"BibTeX issue: {line.strip()}")

    # Check compiled .bbl entries for conference+arXiv mixups or lowercase sentence starts after '?'.
    for entry in bbl_text.split(r"\bibitem")[1:]:
        flat = " ".join(entry.split())
        if VENUE_RE.search(flat) and re.search(r"\barxiv\b", flat, re.IGNORECASE):
            errors.append(f"Compiled .bbl mixes venue and arXiv: {flat[:140]!r}")
        if re.search(r"\?\s+[a-z]", flat):
            errors.append(f"Compiled .bbl has uncapitalized word after '?': {flat[:140]!r}")

    return errors


def extract_pdf_text(pdf_path: Path) -> list[str] | None:
    """Extract per-page text from a PDF using macOS Swift PDFKit or pdftotext."""
    swift = shutil.which("swift")
    if swift:
        script = (
            "import Foundation\n"
            "import PDFKit\n"
            "let url = URL(fileURLWithPath: CommandLine.arguments[1])\n"
            "guard let doc = PDFDocument(url: url) else { exit(2) }\n"
            "for i in 0..<doc.pageCount {\n"
            "    print(\"<<<PAGE \\(i+1)>>>\")\n"
            "    print(doc.page(at: i)?.string ?? \"\")\n"
            "}\n"
        )
        proc = subprocess.run(
            [swift, "-e", script, str(pdf_path)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and "<<<PAGE 1>>>" in proc.stdout:
            parts = re.split(r"<<<PAGE \d+>>>\n?", proc.stdout)
            return [p for p in parts[1:]]

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, "--", str(pdf_path), "-"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            pages = proc.stdout.split("\f")
            if pages and not pages[-1].strip():
                pages = pages[:-1]
            return pages
    return None


def check_pdf_pages(pages: list[str]) -> list[str]:
    """Audit extracted PDF page text for broken markers, venue+arXiv, or orphan pages."""
    errors: list[str] = []
    if len(pages) < 8:
        errors.append(f"Unexpectedly short PDF ({len(pages)} pages)")
    for idx, text in enumerate(pages, start=1):
        nonws = len(re.sub(r"\s+", "", text))
        if nonws == 0:
            errors.append(f"PDF page {idx} is blank")
        elif idx < len(pages) and nonws < 400 and "Figure 1:" not in text and "Table " not in text:
            errors.append(
                f"PDF page {idx} is an interior sparse/orphan page ({nonws} non-whitespace chars)"
            )
        if "[?]" in text or "(?)" in text or "??" in text or re.search(r"(?:^|\s)\?(?:\s|$)", text):
            errors.append(f"Broken citation or cross-reference marker on PDF page {idx}")
        if re.search(r"\(arXiv:\d{4}\.\d+", text):
            errors.append(f"Found parenthetical '(arXiv:...)' in rendered PDF on page {idx}")
        if re.search(r"et al\.\s*\([^)]*et al\.,", text):
            errors.append(f"Doubled 'et al.' author citation in rendered PDF on page {idx}")
    return errors


def check_pdf(pdf_path: Path, *, require_extractor: bool = False) -> list[str]:
    """Verify rendered PDF contains no broken citations/refs, orphan pages, or venue+arXiv patterns."""
    if not pdf_path.exists():
        return [f"Missing PDF: {pdf_path}"]
    pages = extract_pdf_text(pdf_path)
    if pages is None:
        if require_extractor:
            return ["No PDF text extractor available (need macOS swift/PDFKit or pdftotext)."]
        return []
    return check_pdf_pages(pages)


def check_tarball_and_build(
    tarball: Path,
    pdf_path: Path,
    *,
    source_dir: Path = PAPER,
    require_tools: bool = True,
) -> list[str]:
    """Verify the arXiv tarball is exact, fresh, self-contained, and compiles cleanly."""
    errors: list[str] = []
    if not tarball.exists():
        return [f"Missing arXiv tarball: {tarball}"]

    expected_members = {"anchor_kda.tex", "references.bib", "anchor_kda.bbl", "figures/trajectory.png", "figures/mechanism.pdf", "figures/direction.pdf"}
    with tarfile.open(tarball, "r:gz") as tf:
        names = set(tf.getnames())

    missing = sorted(expected_members - names)
    extra = sorted(names - expected_members)
    if missing:
        errors.append(f"arXiv tarball missing required files: {missing}")
    if extra:
        errors.append(f"arXiv tarball contains unexpected extra files: {extra}")
    if missing:
        return errors

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        extracted = root / "extracted"
        extracted.mkdir()
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(extracted, filter="data")

        # Verify tarball source files match the working paper/ directory (catches stale tarballs).
        for rel in ("anchor_kda.tex", "references.bib", "figures/trajectory.png", "figures/mechanism.pdf", "figures/direction.pdf"):
            repo_file = source_dir / rel
            if repo_file.exists() and (extracted / rel).read_bytes() != repo_file.read_bytes():
                errors.append(f"arXiv tarball copy of '{rel}' is stale relative to paper/{rel}")

        packaged_bbl = (extracted / "anchor_kda.bbl").read_text(encoding="utf-8", errors="replace")

        tectonic = shutil.which("tectonic") or (
            "/opt/homebrew/bin/tectonic" if Path("/opt/homebrew/bin/tectonic").exists() else None
        )
        if not tectonic:
            if require_tools:
                errors.append("tectonic is not installed; cannot verify clean tarball compilation.")
        else:
            # Rebuild from references.bib (removing prebuilt .bbl) and verify byte-identical .bbl + clean logs.
            fresh = root / "from_bib"
            fresh.mkdir()
            with tarfile.open(tarball, "r:gz") as tf:
                tf.extractall(fresh, filter="data")
            (fresh / "anchor_kda.bbl").unlink()
            env = dict(os.environ)
            proc = subprocess.run(
                [tectonic, "--keep-intermediates", "--keep-logs", "anchor_kda.tex"],
                cwd=fresh, capture_output=True, text=True, env=env, check=False,
            )
            if proc.returncode != 0:
                errors.append(f"Fresh BibTeX rebuild failed: {proc.stderr[-600:]}")
            else:
                log_text = (fresh / "anchor_kda.log").read_text(encoding="utf-8", errors="replace")
                blg_text = (fresh / "anchor_kda.blg").read_text(encoding="utf-8", errors="replace")
                fresh_bbl = (fresh / "anchor_kda.bbl").read_text(encoding="utf-8", errors="replace")
                errors.extend(check_build_logs(log_text, blg_text, fresh_bbl))
                if fresh_bbl != packaged_bbl:
                    errors.append("Packaged anchor_kda.bbl differs from fresh BibTeX build (stale .bbl in tarball)")
                errors.extend(check_pdf(fresh / "anchor_kda.pdf", require_extractor=require_tools))

    errors.extend(check_pdf(pdf_path, require_extractor=require_tools))
    return errors


def check_crossrefs(tex: str) -> list[str]:
    """Ensure every figure and table label is referenced in the prose (no orphan tables/figures)."""
    errors: list[str] = []
    clean = _strip_comments(tex)
    labels = re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", clean)
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
    for label in labels:
        if label not in refs:
            errors.append(f"Orphaned float label never referenced in prose: {label}")
    if re.search(r"\bungated baseline\b", clean, re.IGNORECASE):
        errors.append("Avoid ambiguous 'ungated baseline'; use 'baseline without value reuse'.")
    return errors


def lint_paper(tex: str, bib_text: str) -> list[str]:
    return (
        check_bibliography(tex, bib_text)
        + check_abstract(tex)
        + check_disclosures(tex)
        + check_crossrefs(tex)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pdf", action="store_true",
                        help="Also audit paper/anchor_kda.pdf when a PDF text extractor is installed.")
    parser.add_argument("--require-pdf-extractor", action="store_true",
                        help="Fail if --check-pdf is passed and neither swift/PDFKit nor pdftotext is installed.")
    parser.add_argument("--check-build", action="store_true",
                        help="Also extract arxiv_anchor_kda.tar.gz, compile cleanly, and audit logs/PDF.")
    args = parser.parse_args(argv)

    tex = (PAPER / "anchor_kda.tex").read_text(encoding="utf-8")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    errors = lint_paper(tex, bib)
    if args.check_build:
        errors.extend(check_tarball_and_build(PAPER / "arxiv_anchor_kda.tar.gz", PAPER / "anchor_kda.pdf"))
    elif args.check_pdf:
        errors.extend(check_pdf(PAPER / "anchor_kda.pdf", require_extractor=args.require_pdf_extractor))

    if errors:
        joined = "\n  - ".join(errors)
        raise SystemExit(f"[FAIL] Paper lint found {len(errors)} issue(s):\n  - {joined}")
    if args.check_build:
        scope = "TeX, BibTeX, disclosures, abstract, clean tarball build, and PDF"
    elif args.check_pdf:
        scope = "TeX, BibTeX, disclosures, abstract, and PDF"
    else:
        scope = "TeX, BibTeX, disclosures, and abstract"
    print(f"[PASS] Paper quality lint ({scope}).")


if __name__ == "__main__":
    main()
