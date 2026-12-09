"""Character inventories, window groups, and case pairs in model order."""

from dataclasses import dataclass
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

PUNCTUATION = """.,;:?!'"()%-@$<>"""
LATIN_LETTERS = ascii_uppercase + ascii_lowercase
SYMBOLS = digits + LATIN_LETTERS + PUNCTUATION
UPPERCASE = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
CYRILLIC_LETTERS = UPPERCASE + UPPERCASE.lower()
CYRILLIC = CYRILLIC_LETTERS + digits + PUNCTUATION

MODELS_DIR = Path(__file__).with_name("models")


@dataclass(frozen=True)
class AlphabetProfile:
    name: str
    labels: str
    groups: dict[str, str]
    pairs: tuple[str, ...]
    image: Path
    trajectory: Path
    guides: Path


def groups(labels, upper, upper_name, lower_name):
    return {
        "Все символы": labels,
        "Буквы": upper + upper.lower(),
        upper_name: upper,
        lower_name: upper.lower(),
        "Цифры": digits,
        "Знаки": PUNCTUATION,
    }


LATIN = AlphabetProfile(
    "Латиница",
    SYMBOLS,
    groups(SYMBOLS, ascii_uppercase, "A–Z", "a–z"),
    tuple(c + c.lower() for c in "ZSCOVWXK"),
    MODELS_DIR / "symbols.npz",
    MODELS_DIR / "trajectory.npz",
    MODELS_DIR / "guides.npz",
)
CYRILLIC_PROFILE = AlphabetProfile(
    "Кириллица",
    CYRILLIC,
    groups(CYRILLIC, UPPERCASE, "А–Я", "а–я"),
    tuple(c + c.lower() for c in "ОСКПШЩМНЖХИЛЦЭЮЯЪЫЬЙФЧ"),
    MODELS_DIR / "cyrillic_symbols.npz",
    MODELS_DIR / "cyrillic_trajectory.npz",
    MODELS_DIR / "cyrillic_guides.npz",
)
PROFILES = (LATIN, CYRILLIC_PROFILE)
BY_LABELS = {profile.labels: profile for profile in PROFILES}
LATIN_GROUPS = LATIN.groups
CYRILLIC_GROUPS = CYRILLIC_PROFILE.groups
CYRILLIC_PAIRS = CYRILLIC_PROFILE.pairs

WRITING_GUIDES = (120.0, 203.2)
