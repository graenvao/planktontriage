from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_app_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=120)
    assert not at.exception, at.exception
    assert any("PlanktonTriage" in (t.value or "") for t in at.title)


def test_smhi_withheld_example_requests_review():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=120)
    box = next(s for s in at.selectbox if "example" in s.label)
    target = next(o for o in box.options if "withheld-flagged" in o)
    at = box.set_value(target).run(timeout=120)
    assert not at.exception, at.exception
    markdown = " ".join(m.value or "" for m in at.markdown)
    assert "Human review requested" in markdown
    assert any("SMHI v2" in (h.value or "") for h in at.subheader)
