from textsplit import split


def test_split_danda_and_marks():
    assert split("আমি ভাত খাই। তুমি কি খাও? দারুণ!") == ["আমি ভাত খাই।", "তুমি কি খাও?", "দারুণ!"]


def test_split_dot_needs_space():
    assert split("দাম ৩.৫ টাকা. পরে দেখা হবে") == ["দাম ৩.৫ টাকা.", "পরে দেখা হবে"]


def test_split_newlines_and_empties():
    assert split("এক\n\n দুই ।  ") == ["এক", "দুই ।"]


def test_split_no_terminator():
    assert split("শুধু একটি বাক্য") == ["শুধু একটি বাক্য"]


def test_split_blank():
    assert split("  \n ") == []
