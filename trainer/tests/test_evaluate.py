from attune_trainer.evaluate import accuracy


def test_perfect_match_is_100():
    assert accuracy(["Hello, World!"], ["hello world"]) == 100.0


def test_corpus_wer_pools_edits_over_all_reference_words():
    # 1 substitution over 4 + 0 over 4 words -> WER 1/8 -> 87.5
    refs = ["one two three four", "five six seven eight"]
    hyps = ["one two tree four", "five six seven eight"]
    assert accuracy(refs, hyps) == 87.5


def test_rounds_to_one_decimal():
    # 1 deletion over 3 words -> 66.666.. -> 66.7
    assert accuracy(["a b c"], ["a b"]) == 66.7


def test_clamps_at_zero():
    assert accuracy(["a"], ["x y z w"]) == 0.0
