"""Word count, loop measure, quality categories and length classes (SM3)."""
from rewire import config
from rewire.data import quality

STUDY = config.load("study")
Q = STUDY["transcript_quality"]
L = STUDY["length_classes"]


def test_word_count_on_whitespace_and_two_character_scripts():
    assert quality.word_count("a day in my life", "en", Q) == 5
    assert quality.word_count("", "en", Q) == 0
    assert quality.word_count("abcd", "zh", Q) == 2          # two characters per word
    assert quality.word_count("abcde", "zh", Q) == 3
    assert quality.word_count("ab cd", "ja", Q) == 2         # whitespace does not count
    assert quality.word_count("ab cd", "zh-Hans", Q) == 2


def test_loop_share_detects_repetition():
    looped = "thanks for watching " * 30
    assert quality.loop_share(looped, "en", Q) > Q["loop_share_threshold"]
    varied = " ".join(f"word{i}" for i in range(100))
    assert quality.loop_share(varied, "en", Q) == 0.0
    assert quality.loop_share("too short", "en", Q) == 0.0   # no complete 4-gram
    assert quality.loop_share("abcdefgh" * 20, "ko", Q) > Q["loop_share_threshold"]


def test_quality_categories_in_order():
    varied = " ".join(f"word{i}" for i in range(60))
    assert quality.quality_category("no_speech", "", None, Q) == "none"
    assert quality.quality_category("ok", "   ", "en", Q) == "none"
    assert quality.quality_category("ok", "only nine words sit in this short little text", "en", Q) == "empty"
    assert quality.quality_category("ok", "thanks for watching please subscribe " * 20, "en", Q) == "loop"
    assert quality.quality_category("ok", " ".join(f"word{i}" for i in range(49)), "en", Q) == "sparse"
    assert quality.quality_category("ok", varied, "en", Q) == "full"


def test_length_classes_of_the_supplement():
    assert quality.length_class(0, L) == "unknown or zero duration"
    assert quality.length_class(None, L) == "unknown or zero duration"
    assert quality.length_class(60, L) == "60 s or less"
    assert quality.length_class(61, L) == "61-180 s"
    assert quality.length_class(180, L) == "61-180 s"
    assert quality.length_class(600, L) == "181-600 s"
    assert quality.length_class(601, L) == "over 600 s"
