from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src/mc_risk/app/pages/Crypto_and_DeFi.py"


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The page run from an empty folder, so it always uses synthetic prices."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception
    return at


def widget(items, label):
    return next(w for w in items if w.label == label)


def test_page_shows_loan_terms_and_says_data_is_synthetic(page):
    assert "SYNTHETIC" in page.warning[0].value
    # Hand-computed: threshold 84% / LTV 60% = 1.40
    assert widget(page.metric, "Health factor").value == "1.40"
    assert float(widget(page.metric, "Chance of liquidation").value.rstrip("%")) > 0


def test_page_does_not_call_a_loan_safe_when_nobody_will_liquidate(page):
    widget(page.slider, "Slippage (%)").set_value(5.0).run()
    assert not page.exception
    assert widget(page.metric, "Chance of liquidation").value == "0.00%"
    assert widget(page.metric, "Highest LTV within limit").value == "n/a"
    assert any("not safety" in w.value for w in page.warning)


def test_page_crash_test_matches_hand_calculation(page):
    widget(page.slider, "Starting LTV (%)").set_value(75).run()
    # 100 of collateral falls to 70 and repays 70 / 1.05 = 66.67 of 75: 11.1% is unpaid.
    assert any("11.1% of the loan" in m.value for m in page.markdown)
