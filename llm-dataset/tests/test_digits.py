from sellerds.digits import fmt, numbers, walk_numbers


def test_numbers_bangla_ascii_commas_ranges():
    assert numbers("১–২ দিন, ২,৫০০ টাকা, 14 inch, ৩.৫ kg") == [1, 2, 2500, 14, 3.5]


def test_fmt_keeps_digit_script():
    assert fmt(2750, "২২০০") == "২৭৫০"
    assert fmt(2750, "2200") == "2750"


def test_walk_numbers_skips_bools_reads_strings():
    assert walk_numbers({"a": True, "b": 3, "c": ["1-2 days", {"d": 4.5}]}) == [3, 1, 2, 4.5]
