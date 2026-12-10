"""Shared language catalog for recognition, translation prompts, and UI selectors."""

# Keep the five original languages first for muscle memory and existing test stability,
# followed by major global, Southeast Asian, and European languages in alphabetical order.
SPOKEN_LANGUAGE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Auto detect", "auto"),
    ("Japanese", "ja"),
    ("English", "en"),
    ("Thai", "th"),
    ("Chinese", "zh"),
    ("Korean", "ko"),
    ("Arabic", "ar"),
    ("Dutch", "nl"),
    ("Filipino / Tagalog", "tl"),
    ("French", "fr"),
    ("German", "de"),
    ("Greek", "el"),
    ("Hindi", "hi"),
    ("Indonesian", "id"),
    ("Italian", "it"),
    ("Malay", "ms"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Russian", "ru"),
    ("Spanish", "es"),
    ("Turkish", "tr"),
    ("Ukrainian", "uk"),
    ("Vietnamese", "vi"),
)

TARGET_LANGUAGE_CHOICES: tuple[tuple[str, str], ...] = (
    ("No translation", "off"),
    ("Japanese", "ja"),
    ("English", "en"),
    ("Thai", "th"),
    ("Chinese", "zh"),
    ("Chinese (Traditional)", "zh-TW"),
    ("Korean", "ko"),
    ("Arabic", "ar"),
    ("Dutch", "nl"),
    ("Filipino / Tagalog", "tl"),
    ("French", "fr"),
    ("German", "de"),
    ("Greek", "el"),
    ("Hindi", "hi"),
    ("Indonesian", "id"),
    ("Italian", "it"),
    ("Malay", "ms"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Russian", "ru"),
    ("Spanish", "es"),
    ("Turkish", "tr"),
    ("Ukrainian", "uk"),
    ("Vietnamese", "vi"),
)

LANGUAGE_NAMES: dict[str, str] = {
    code: name for name, code in (*SPOKEN_LANGUAGE_CHOICES, *TARGET_LANGUAGE_CHOICES)
    if code not in {"auto", "off"}
}
LANGUAGE_NAMES["auto"] = "the detected source language"
