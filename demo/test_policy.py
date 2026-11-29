from policy import allowed


def test_below_limit():
    assert allowed(99) is True


def test_at_limit():
    assert allowed(100) is True


def test_above_limit():
    assert allowed(101) is False
