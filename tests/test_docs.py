"""The docs' generated files: every chart and figure renders as well-formed SVG
with a title and a description, and each figure's facts still match their
sources (scripts/sync_docs.py --check, run in CI, checks they are current)."""
import os
import sys
import warnings
import xml.dom.minidom

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import docfigs  # noqa: E402
import sync_docs  # noqa: E402


def test_targets_render():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # overflow, invalid value: bad figure math
        targets = sync_docs.targets()
    svgs = {p: t for p, t in targets.items() if p.endswith(".svg")}
    assert all(os.path.join(sync_docs.ASSETS, n) in svgs for n in docfigs.FIGURES)
    assert len(svgs) > len(docfigs.FIGURES)     # the charts too
    for path, text in svgs.items():
        doc = xml.dom.minidom.parseString(text.encode("utf-8"))
        root = doc.documentElement
        assert root.tagName == "svg", path
        assert root.getElementsByTagName("title")[0].firstChild.data.strip(), path
        assert root.getElementsByTagName("desc")[0].firstChild.data.strip(), path


def test_rule_figure_is_mlb():
    """The candidates the figure draws are the ones tools/mlb.py chooses among."""
    import numpy as np
    x = docfigs.RULE_BLOCK
    lf, df = docfigs.mlb._q4_search(np.asarray(x, np.float32)[None])
    best = min(docfigs.fit_candidates(x), key=lambda c: docfigs.weighted_error(x, c[1], c[0]))
    assert best[0] == float(df[0]) and best[1] == lf[0].tolist()


def test_mlb_layout_is_write_mlb(tmp_path):
    """The file map's layout, from shapes alone, is what write_mlb writes."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import gen_random
    import mlb
    small = dict(dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab=96, max_seq=32,
                 rope_theta=10000.0, norm_eps=1e-5)
    for shared, wtype, q8, scales in ((1, "q4", (), "f16"), (0, "q4", ("v", "down", "cls"), "f32"),
                                      (0, "q8", (), "f16")):
        cfg, w = gen_random.generate(dict(small), seed=2)
        cfg = dict(cfg, shared_classifier=shared)
        if shared:
            w.pop("wcls", None)
        layout = mlb.write_mlb(str(tmp_path / "m.mlb"), cfg, w, wtype, list(q8), scales=scales)
        assert docfigs.mlb_layout(dict(cfg, q8=q8), wtype, scales) == layout, (shared, wtype, q8, scales)


def test_workflow_check_refuses_a_mismatch():
    """check_workflows holds the figure to the workflow files: a new workflow, a
    changed call or a lost trigger fails it."""
    import copy
    info = docfigs.workflow_info()
    docfigs.check_workflows(info)
    bad = []
    extra = copy.deepcopy(info)
    extra["new.yml"] = {"name": "New", "triggers": {"push"}, "push": {"branches"}, "calls": None, "jobs": []}
    bad.append(extra)
    call = copy.deepcopy(info)
    call["hf-models.yml"]["calls"] = None
    bad.append(call)
    tag = copy.deepcopy(info)
    tag["release.yml"]["push"] = {"branches"}      # pushed to main instead of a tag
    bad.append(tag)
    for b in bad:
        try:
            docfigs.check_workflows(b)
        except RuntimeError:
            continue
        raise AssertionError("check_workflows accepted a mismatch")


def test_tokenizer_example_is_consistent():
    pieces = [p for p, _, _ in docfigs.TOK_PIECES]
    assert "".join(pieces) == docfigs.TOK_TEXT
    word = next(p for p, _, k in docfigs.TOK_PIECES if k == "merge")
    assert all("".join(row) == word for row in docfigs.TOK_MERGES)
    assert docfigs.TOK_MERGES[0] == list(word)
    assert [t for t, _ in docfigs.TOK_MERGED] == docfigs.TOK_MERGES[-1]


def test_alt_text_numbers_are_in_the_figure():
    """A number an alt text gives for a diagram is in that diagram's description."""
    import re
    docs = os.path.join(ROOT, "docs")
    for page in os.listdir(docs):
        if not page.endswith(".md"):
            continue
        with open(os.path.join(docs, page), encoding="utf-8") as f:
            for alt, name in re.findall(r"!\[([^\]]*)\]\(assets/([\w-]+\.svg)\)", f.read()):
                if name not in docfigs.FIGURES:
                    continue
                svg = re.sub(r"<style>.*?</style>", " ", docfigs.FIGURES[name](), flags=re.S)
                words = re.sub(r"<[^>]+>", " ", svg)        # title, description and labels, no attributes
                for n in re.findall(r"\d+(?:\.\d+)?", alt):
                    assert re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", words), \
                        f"{page}: alt text of {name} says {n}, the figure does not"
