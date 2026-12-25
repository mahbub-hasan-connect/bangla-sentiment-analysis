import pytest

from clean_text import clean_text, compare_key


@pytest.mark.parametrize(
    "before, after",
    [
        # links and spaces
        ("ভিডিও https://youtu.be/abc123 দেখুন", "ভিডিও দেখুন"),
        ("  খাবার   ভালো\n ছিল ", "খাবার ভালো ছিল"),
        # repeated letters, clusters and vowel signs
        ("আহহহহহ কি মজা", "আহহ কি মজা"),
        ("হাহাহাহাহা", "হাহা"),
        ("কিন্তুু", "কিন্তু"),
        # numbers stay as they are
        ("দাম 1000 টাকা, ওজন ৫.৫ কেজি", "দাম 1000 টাকা , ওজন ৫.৫ কেজি"),
        # normal double letters stay
        ("আল্লাহ সবাইকে উত্তম বিচার দিন", "আল্লাহ সবাইকে উত্তম বিচার দিন"),
        # emojis and punctuation stay, but long runs become two
        ("দারুণ❤️❤️❤️❤️", "দারুণ ❤ ❤"),
        ("দারুণ ❤ ❤ ❤ ❤", "দারুণ ❤ ❤"),
        ("সেরা👍🏽", "সেরা 👍"),
        ("কী বলেন!!!!", "কী বলেন ! !"),
        # invisible characters
        ("অ\u200cনেক ভা\u200cলো", "অনেক ভালো"),
        # two ways of typing the same thing
        ("\u0985\u09beবার", "আবার"),
        ("ভালো৷", "ভালো ।"),
        # nothing left
        ("   ", ""),
    ],
)
def test_before_and_after(before, after):
    assert clean_text(before) == clean_text(after) == after


def test_app_input_looks_like_training_data():
    # The dataset puts spaces around punctuation; people typing in the app do not.
    assert clean_text("ভালো।খুব ভালো!") == clean_text("ভালো । খুব ভালো !")


def test_two_ways_of_storing_the_same_letter():
    assert clean_text("ভ\u09df") == clean_text("ভ\u09af\u09bc")


def test_compare_key_finds_copies():
    assert compare_key("দাম ১০ টাকা !") == compare_key("দাম  10 টাকা")
    assert compare_key("খাবার ভালো") != compare_key("খাবার ভালো না")


def test_compare_key_of_emojis_is_not_empty():
    assert compare_key("❤") != compare_key("☹")
