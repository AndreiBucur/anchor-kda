"""Mutation tests for paper/lint_paper.py (publication quality gate)."""
import tarfile
import pytest

from paper import lint_paper as lint


@pytest.fixture(scope="module")
def tex():
    return (lint.PAPER / "anchor_kda.tex").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def bib():
    return (lint.PAPER / "references.bib").read_text(encoding="utf-8")


def test_published_manuscript_passes_lint(tex, bib):
    assert lint.lint_paper(tex, bib) == []


def test_catches_venue_plus_arxiv_duplication(tex, bib):
    bad_conf = bib.replace(
        "booktitle = {International Conference on Learning Representations (ICLR)},\n  year      = {2025}",
        "booktitle = {International Conference on Learning Representations (ICLR) (arXiv:2411.12537)},\n  year      = {2025}",
        1,
    )
    assert any("mixes arXiv" in e for e in lint.check_bibliography(tex, bad_conf))

    # Also catch @article journal+arXiv mixing (previously bypassed when 'arxiv' appeared in journal).
    bad_journal = bib.replace(
        "journal = {Transactions on Machine Learning Research},",
        "journal = {Transactions on Machine Learning Research (arXiv:2605.03953)},",
        1,
    )
    assert any("mixes arXiv" in e for e in lint.check_bibliography(tex, bad_journal))


def test_catches_lazy_et_al_in_bib(tex, bib):
    bad_bib = bib.replace("Zhou, Zhanchao and Wu, Tianyi", "Zhou, Zhanchao et al.")
    assert bad_bib != bib
    assert any("et al." in e for e in lint.check_bibliography(tex, bad_bib))


def test_parse_bib_handles_quoted_accents():
    parsed = lint.parse_bib(
        '@inproceedings{foo2025, author = "J{\\"o}rg Franke and T{\\\'e}a Wright", '
        'title = "A Test", booktitle = "ICLR", year = "2025"}'
    )
    assert parsed["foo2025"]["author"] == r'J{\"o}rg Franke and T{\'e}a Wright'


def test_strip_comments_handles_linebreak_before_percent():
    assert lint._strip_comments(r"row 1 \\% trailing comment" + "\n" + r"50\% real") == "row 1 \\\\\n50\\% real"


def test_catches_manual_thebibliography(tex, bib):
    bad_tex = tex.replace(r"\bibliography{references}", r"\begin{thebibliography}{1}\end{thebibliography}")
    assert any("thebibliography" in e for e in lint.check_bibliography(bad_tex, bib))


def test_catches_doubled_author_citation_with_and_without_optargs(tex, bib):
    bad_tex = tex.replace(r"\citet{liu2026hybridpos}", r"Liu et al.~\citep{liu2026hybridpos}")
    assert any("Doubled author" in e for e in lint.check_bibliography(bad_tex, bib))

    bad_opt = tex.replace(r"\citet{liu2026hybridpos}", r"Liu et al.~\citep[Sec.~2]{liu2026hybridpos}")
    assert any("Doubled author" in e for e in lint.check_bibliography(bad_opt, bib))


def test_catches_uncited_and_undefined_keys(tex, bib):
    extra = bib + "\n@article{orphan2026, title={X}, author={A}, journal={arXiv preprint arXiv:2601.00001}, year={2026}}\n"
    assert any("Uncited" in e for e in lint.check_bibliography(tex, extra))
    bad_tex = tex.replace(r"\citep{ruler,nolima}", r"\citep{ruler,nolima,nonexistent2099}")
    assert any("Undefined" in e for e in lint.check_bibliography(bad_tex, bib))


def test_catches_bib_after_appendix(tex, bib):
    moved = tex.replace(r"\bibliography{references}", "").replace(
        r"\end{document}", "\\bibliography{references}\n\\end{document}"
    )
    assert any("before \\appendix" in e for e in lint.check_bibliography(moved, bib))


def test_catches_unprotected_title_after_question_mark(tex, bib):
    bad_bib = bib.replace("? {Try}", "? Try")
    assert any("brace-protected" in e for e in lint.check_bibliography(tex, bad_bib))

    # Even if one '?' is protected, a second unprotected '?' must still fail.
    bad_multi = bib.replace("? {Try} {ARC}", "? {Try}? Unprotected {ARC}")
    assert any("brace-protected" in e for e in lint.check_bibliography(tex, bad_multi))


def test_catches_ambiguous_abstract_phrases(tex):
    bad_tex = tex.replace("Given the same weights and input", "At fixed weights")
    assert any("at fixed weights" in e for e in lint.check_abstract(bad_tex))

    no_graph = tex.replace("from the computational graph ", "")
    assert any("computational graph" in e for e in lint.check_abstract(no_graph))


def test_catches_ai_disclosure_regressions(tex):
    collapsed = tex.replace(r"\paragraph{Manuscript writing and editing.}", "")
    assert any("separate technical/engineering" in e for e in lint.check_disclosures(collapsed))

    inline = tex.replace(r"\section*{Disclosure of AI assistance}", r"\paragraph{Use of AI assistance.}")
    errs2 = lint.check_disclosures(inline)
    assert any("dedicated section" in e or "Missing dedicated" in e for e in errs2)


def test_catches_orphaned_tables_and_ungated_baseline(tex):
    orphaned = tex.replace(r"\ref{tab:swla_niah}", "Table 16")
    assert any("tab:swla_niah" in e for e in lint.check_crossrefs(orphaned))

    bad_label = tex.replace("baseline without value reuse", "ungated baseline", 1)
    assert any("ungated baseline" in e for e in lint.check_crossrefs(bad_label))


def test_catches_natbib_and_build_log_and_bbl_issues():
    errs = lint.check_build_logs(
        "Package natbib Warning: Citation `foo' on page 1 undefined.\n"
        "Missing character: There is no ✓ in font cmr10!\n"
        "Overfull \\hbox (12.4pt too wide)\n",
        "Warning--empty year in foo\n",
        r"\bibitem[X(2025)]{x} X. Title? bad case. In \emph{TMLR (arXiv:2501.00001)}, 2025.",
    )
    assert any("Undefined citation" in e for e in errs)
    assert any("Missing character" in e for e in errs)
    assert any("Overfull" in e for e in errs)
    assert any("BibTeX issue" in e for e in errs)
    assert any("mixes venue and arXiv" in e for e in errs)
    assert any("uncapitalized word" in e for e in errs)


def test_catches_pdf_orphan_and_broken_markers():
    good_pages = ["X" * 1000 for _ in range(10)]
    assert lint.check_pdf_pages(good_pages) == []

    bad_pages = list(good_pages)
    bad_pages[3] = "Two orphan lines only."
    bad_pages[5] = "As shown by ? and (arXiv:2501.00001) and Liu et al. (Liu et al., 2026)."
    errs = lint.check_pdf_pages(bad_pages)
    assert any("orphan page" in e for e in errs)
    assert any("Broken citation" in e for e in errs)
    assert any("parenthetical '(arXiv:...)'" in e for e in errs)
    assert any("Doubled 'et al.'" in e for e in errs)


def test_catches_missing_extra_and_stale_tarball_members(tmp_path):
    # Missing anchor_kda.bbl must return an error cleanly (not crash with FileNotFoundError).
    tb_missing = tmp_path / "missing.tar.gz"
    with tarfile.open(tb_missing, "w:gz") as tf:
        for name in ("anchor_kda.tex", "references.bib", "figures/trajectory.png"):
            tf.add(lint.PAPER / name, arcname=name)
    errs = lint.check_tarball_and_build(tb_missing, lint.PAPER / "anchor_kda.pdf", require_tools=False)
    assert any("missing required files" in e for e in errs)

    # Extra hidden file and stale .tex must both be flagged.
    stale_tex = tmp_path / "anchor_kda.tex"
    stale_tex.write_text("stale content", encoding="utf-8")
    junk = tmp_path / "._junk"
    junk.write_text("macOS appledouble", encoding="utf-8")
    bbl = tmp_path / "anchor_kda.bbl"
    bbl.write_text("dummy", encoding="utf-8")
    tb_dirty = tmp_path / "dirty.tar.gz"
    with tarfile.open(tb_dirty, "w:gz") as tf:
        tf.add(stale_tex, arcname="anchor_kda.tex")
        tf.add(lint.PAPER / "references.bib", arcname="references.bib")
        tf.add(lint.PAPER / "figures/trajectory.png", arcname="figures/trajectory.png")
        for name in ("figures/mechanism.pdf", "figures/direction.pdf"):
            tf.add(lint.PAPER / name, arcname=name)
        tf.add(bbl, arcname="anchor_kda.bbl")
        tf.add(junk, arcname="._junk")
    errs2 = lint.check_tarball_and_build(tb_dirty, lint.PAPER / "anchor_kda.pdf", require_tools=False)
    assert any("unexpected extra files" in e for e in errs2)
    assert any("stale relative to paper/anchor_kda.tex" in e for e in errs2)
