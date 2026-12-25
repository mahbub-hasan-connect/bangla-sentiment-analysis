"""Every sentence on the page, in English and Bangla.

Both languages are sent to the browser, and the language switch shows one of
them. That way switching is instant and needs no request to the server.
"""

from typing import NamedTuple

BANGLA_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


class Text(NamedTuple):
    en: str
    bn: str

    def fill(self, **values: "str | Text") -> "Text":
        """Put values into the {places} of both languages, with Bangla digits in Bangla."""
        values = {key: as_text(value) for key, value in values.items()}
        return Text(
            self.en.format(**{key: value.en for key, value in values.items()}),
            self.bn.format(**{key: value.bn for key, value in values.items()}),
        )

    def html(self) -> str:
        return f'<span class="lang-en">{self.en}</span><span class="lang-bn">{self.bn}</span>'


def as_text(value: "str | Text") -> Text:
    """Return a number written in both digit styles. A Text stays as it is."""
    return value if isinstance(value, Text) else Text(value, value.translate(BANGLA_DIGITS))


def percent(share: float) -> Text:
    """0.904 becomes 90% and ৯০%."""
    return as_text(f"{share * 100:.0f}%")


LABELS = {
    "positive": Text("Positive", "ইতিবাচক"),
    "neutral": Text("Neutral", "নিরপেক্ষ"),
    "negative": Text("Negative", "নেতিবাচক"),
}

TITLE = "Bangla Sentiment Classifier"

INPUT_HEADING = Text("Enter a Bangla comment", "একটি বাংলা মন্তব্য করুন")
INPUT_PLACEHOLDER = Text("Type your comment here...", "এখানে আপনার কমেন্ট লিখুন...")
CHOOSE_MODEL = Text("Choose model", "মডেল নির্বাচন করুন")
ANALYZE = Text("Analyze", "বিশ্লেষণ করুন")
TRY_EXAMPLE = Text("Or try an example", "অথবা একটা উদাহরণ দেখুন")

RESULT_HEADING = Text("Result", "ফলাফল")
RESULT_DONE = Text("Analysis complete", "বিশ্লেষণ শেষ")
RESULT_EMPTY = Text("Write a comment and press Analyze.", "কমেন্ট লিখে “বিশ্লেষণ করুন” চাপুন।")
RESULT_NOT_BANGLA = Text("Please write the comment in Bangla letters.", "কমেন্টটা বাংলা অক্ষরে লিখুন।")
RESULT_NO_MODEL = Text(
    "The models could not be loaded. Please try again later.",
    "মডেল লোড করা যায়নি। একটু পরে আবার চেষ্টা করুন।",
)
LEFT_OUT = Text("Not available right now: {models}", "এখন পাওয়া যাচ্ছে না: {models}")
BEST_GUESS = Text("Best guess", "মডেলের আন্দাজ")
NOT_SURE = Text("Not sure about this one.", "মডেল এটা নিয়ে শিওর না।")
CONFIDENCE_NOTE = Text(
    'At this confidence, the model got <b class="nowrap">{right} of 100</b> test comments right.',
    "কনফিডেন্স {range} হলে, টেস্টের প্রতি ১০০টা কমেন্টের মধ্যে "
    '<b class="nowrap">{right}টায়</b> মডেল ঠিক বলেছে।',
)
BAND_LOWEST = Text("below {high}%", "{high}%-এর কম")
BAND_MIDDLE = Text("{low}–{high}%", "{low}–{high}%")
BAND_HIGHEST = Text("{low}% or more", "{low}% বা তার বেশি")

OTHER_MODEL = Text("The other model says", "অন্য মডেল যা বলছে")

COMPARE_HEADING = Text("Model comparison", "মডেল তুলনা")
TEST_SCORES = Text("Test scores", "টেস্ট স্কোর")
ACCURACY = "accuracy"
MACRO_F1 = "macro-F1"
COMPARE_NOTE = Text(
    "Tested once on {comments} new comments. The full BanglaBERT scored {macro_f1} and "
    "{accuracy}. It is not in this demo.",
    "মডেল আগে দেখেনি এমন {comments}টা কমেন্টে একবারই টেস্ট করে এই স্কোর পাওয়া গেছে। "
    "বড় BanglaBERT পেয়েছে {macro_f1} আর {accuracy}, তবে সেটা এই ডেমোতে নেই।",
)

FOOTER = Text(
    "Trained on SentNoB, an open dataset of Bangla social media comments. "
    "It may misread neutral, wishful or funny comments.",
    "সোশাল মিডিয়ার বাংলা কমেন্টের ওপেন ডেটাসেট SentNoB দিয়ে ট্রেইন করানো। "
    "নিরপেক্ষ, ইচ্ছামূলক বা ফানি কমেন্টে ভুল হতে পারে।",
)
DEVELOPED_BY = Text("Developed by", "তৈরি করেছেন")
DEVELOPER = "Mahbub Hasan"
DEVELOPER_URL = "https://github.com/mahbub-hasan-connect"

EXAMPLES = (
    "রান্নাটা দারুণ হয়েছে, ধন্যবাদ আপু ❤️",
    "ভাই, দোকানটা কোথায়?",
    "খুব বাজে সার্ভিস, আর কখনো যাব না",
)
