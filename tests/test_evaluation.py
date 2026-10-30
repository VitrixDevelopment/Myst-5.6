from myst.evaluation import extract_number


def test_extract_number():
    assert extract_number("Reasoning...\n#### 1,234") == "1234"
    assert extract_number("The answer is 42.") == "42"
    assert extract_number("no digits") is None
