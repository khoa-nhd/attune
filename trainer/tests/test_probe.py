from attune_trainer.probe import choose_tier, estimate_eta


def test_choose_tier():
    assert choose_tier("cuda", 4.0, 8) == "small_en"
    assert choose_tier("cuda", 6.0, 4) == "small_en"
    assert choose_tier("cuda", 2.0, 16) == "base_en"
    assert choose_tier("cuda", 3.0, 16) == "base_en"
    assert choose_tier("cuda", 2.0, 4) == "vocab_only"
    assert choose_tier("mps", None, 16) == "small_en"
    assert choose_tier("cpu", None, 16) == "small_en"
    assert choose_tier("cpu", None, 8) == "base_en"
    assert choose_tier("cpu", None, 7.9) == "vocab_only"


def test_eta():
    assert estimate_eta("cuda", "small_en", 600, False) == round(120 + 600 * 5 * 0.15)
    assert estimate_eta("cuda", "small_en", 600, True) == round(120 + 600 * 5 * 0.15) + 600
    assert estimate_eta("cpu", "base_en", 100, False) == round(120 + 100 * 5 * 0.8)
    assert estimate_eta("mps", "small_en", 100, False) == round(120 + 100 * 5 * 0.6)
    assert estimate_eta("cpu", "vocab_only", 600, True) == 0
