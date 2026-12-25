"""One cleaning function, used for training, testing and the web app."""

import re
import unicodedata

LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

# Characters you cannot see (zero-width joiners, emoji style marks) and emoji
# skin tones. They make two copies of the same word or emoji look different.
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060\ufe0e\ufe0f\ufeff\U0001f3fb-\U0001f3ff]")

# Two ways of typing the same thing, turned into the usual one.
SAME_CHARACTER = {
    "\u0985\u09be": "\u0986",  # অ followed by the sign া, which looks like আ
    "\u09f7": "\u0964",  # ৷ (an old currency mark) typed as the full stop ।
}
BANGLA_TO_ENGLISH_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# A vowel sign (or another attached mark) typed twice is always a typo.
DOUBLED_SIGN = re.compile("([\u0981-\u0983\u09be-\u09cd])\\1+")

# The same letter, or consonant with its vowel sign, three or more times.
# \d is left out, so a price like 1000 stays 1000.
CONSONANT = "[\u0995-\u09b9]\u09bc?[\u09be-\u09cc]?"
REPEATED_LETTER = re.compile(rf"({CONSONANT}|[^\W\d_])\1{{2,}}")

# Anything that is not a letter, digit, space or Indic vowel sign:
# punctuation, symbols and emojis.
SYMBOL = "[^\\w\\s\u0900-\u0963\u0966-\u09ff]"
NUMBER_MARK = r"(?<=\d)[.,:/-](?=\d)"  # the dot in 5.4, the dash in 10-15
SPACED_SYMBOL = re.compile(f"({NUMBER_MARK})|({SYMBOL})")
REPEATED_SYMBOL = re.compile(rf"({SYMBOL})(?:\s*\1){{2,}}")


def clean_text(text):
    """Return a tidy copy of one comment. Emojis and punctuation are kept."""
    text = unicodedata.normalize("NFC", str(text))
    text = LINK.sub(" ", text)
    text = INVISIBLE.sub("", text)
    for typed, usual in SAME_CHARACTER.items():
        text = text.replace(typed, usual)
    text = DOUBLED_SIGN.sub(r"\1", text)
    text = REPEATED_LETTER.sub(r"\1\1", text)
    text = SPACED_SYMBOL.sub(lambda m: m[1] or f" {m[2]} ", text)
    text = REPEATED_SYMBOL.sub(r"\1 \1", text)
    return " ".join(text.split())


def compare_key(text):
    """Return only the letters and digits, to spot copies of one comment.

    "দাম ১০ টাকা !" and "দাম 10 টাকা" get the same key.
    """
    cleaned = clean_text(text)
    key = re.sub(rf"{SYMBOL}|[\s_]", "", cleaned).casefold()
    key = key.translate(BANGLA_TO_ENGLISH_DIGITS)
    return key or cleaned  # a comment made only of emojis keeps them
