from make_kaggle_zip import FILES


def test_the_test_set_is_never_packed():
    names = [path.name for path in FILES]

    assert "test.csv" not in names
    assert {"train.csv", "val.csv", "score.py"} <= set(names)
