import unicodedata
from collections.abc import Iterable

LANGUAGE_NAMES = {
    "af": "afrikaans", "am": "amharic", "ar": "arabic", "as": "assamese", "az": "azerbaijani", "ba": "bashkir",
    "be": "belarusian", "bg": "bulgarian", "bn": "bengali", "bs": "bosnian", "cs": "czech", "da": "danish",
    "de": "german", "el": "greek", "en": "english", "es": "spanish", "et": "estonian", "fa": "persian",
    "fi": "finnish", "fr": "french", "gu": "gujarati", "he": "hebrew", "hi": "hindi", "hr": "croatian",
    "hu": "hungarian", "hy": "armenian", "id": "indonesian", "is": "icelandic", "it": "italian", "ja": "japanese",
    "ka": "georgian", "kk": "kazakh", "km": "khmer", "kn": "kannada", "ko": "korean", "ku": "kurdish",
    "ky": "kyrgyz", "lo": "lao", "lt": "lithuanian", "lv": "latvian", "mk": "macedonian", "ml": "malayalam",
    "mn": "mongolian", "mr": "marathi", "ms": "malay", "my": "burmese", "nl": "dutch", "no": "norwegian",
    "or": "odia", "pa": "punjabi", "pl": "polish", "pt": "portuguese", "ro": "romanian", "ru": "russian",
    "si": "sinhala", "sk": "slovak", "sl": "slovenian", "sq": "albanian", "sr": "serbian", "sv": "swedish",
    "ta": "tamil", "te": "telugu", "tg": "tajik", "th": "thai", "tk": "turkmen", "tr": "turkish", "tt": "tatar",
    "uk": "ukrainian", "ur": "urdu", "uz": "uzbek", "vi": "vietnamese", "yue": "cantonese", "zh": "chinese",
}  # fmt: skip
LANGUAGES_WITHOUT_SPACES = {"ja", "km", "lo", "my", "th", "yue", "zh"}

# Other codes and names in use for the languages above, in the form _normalize() returns
ALIASES = {
    "castilian": "es", "ckb": "ku-sorani", "cmn": "zh", "farsi": "fa", "flemish": "nl", "in": "id", "iw": "he",
    "kmr": "ku-kurmanji", "mandarin": "zh", "moldavian": "ro", "moldovan": "ro", "myanmar": "my", "nb": "no-bokmal",
    "nn": "no-nynorsk", "nynorsk": "no-nynorsk", "panjabi": "pa", "sinhalese": "si",
    "zh-cn": "zh-hans", "zh-hk": "zh-hant", "zh-mo": "zh-hant", "zh-sg": "zh-hans", "zh-tw": "zh-hant",
    **{name: code for code, name in LANGUAGE_NAMES.items()},
}  # fmt: skip


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.strip().lower().replace("_", "-"))
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def base_code(code: str) -> str:
    """The language of a tinyasr code, which can name a variant: "uz" for "uz-Cyrl", "sr" for "sr_latn"."""
    return _normalize(code).split("-")[0]


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(base_code(code), code)


def find_language(value: str, available: Iterable[str]) -> str | None:
    """
    Finds the code among the available ones that a code ("en", "en-US", "uz-Cyrl", "nb") or an English name stands for.
    A language without a variant gives its first available variant, e.g. "zh" gives "zh-Hans".
    """
    codes = {_normalize(code): code for code in available}
    wanted = _normalize(value)
    for candidate in (wanted, wanted.split("-")[0]):
        candidate = ALIASES.get(candidate, candidate)
        if candidate in codes:
            return codes[candidate]
        base = candidate.split("-")[0]
        # Without the requested variant, any variant of the language is better than none
        variants = [code for normalized, code in codes.items() if normalized.split("-")[0] == base]
        if variants:
            return variants[0]
    return None
