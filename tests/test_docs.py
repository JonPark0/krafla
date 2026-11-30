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


def test_figure_sources_are_checked():
    """The figures that read the repository refuse a source they do not match."""
    assert {"x86", "avx512vnni", "neon", "dotprod"} <= set(docfigs.tile_sizes())
    assert set(docfigs.workflow_info()) == ({f for _, _, items in docfigs.WORKFLOW_LANES for f, _ in items}
                                            | set(docfigs.WORKFLOW_CALLS.values()))
    assert all(a in docfigs.LAYERS and b in docfigs.LAYERS for a, b in docfigs.include_graph())
