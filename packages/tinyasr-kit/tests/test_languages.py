import pytest
from tinyasr_kit.languages import LANGUAGE_NAMES, base_code, find_language
from tinyasr_kit.models import MODEL_FILES


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("en", "en"), ("EN", "en"), ("en-US", "en"), ("English", "en"), ("zh", "zh-Hans"), ("zh-TW", "zh-Hant"),
        ("nb", "no-Bokmål"), ("uz_cyrl", "uz-Cyrl"), ("sr-Latn", "sr_latn"), ("Kurdish", "ku-Kurmanji"), ("xx", None),
    ],
)  # fmt: skip
def test_find_language(value, code):
    assert find_language(value, MODEL_FILES) == code


def test_every_model_language_has_a_name():
    assert {base_code(code) for code in MODEL_FILES} == set(LANGUAGE_NAMES)
