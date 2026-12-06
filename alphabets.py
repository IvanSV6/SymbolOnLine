"""Character inventories, window groups, and case pairs in model order."""

from string import ascii_lowercase, ascii_uppercase, digits

PUNCTUATION = """.,;:?!'"()%-@$<>"""
LATIN_LETTERS = ascii_uppercase + ascii_lowercase
SYMBOLS = digits + LATIN_LETTERS + PUNCTUATION
UPPERCASE = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
CYRILLIC_LETTERS = UPPERCASE + UPPERCASE.lower()
CYRILLIC = CYRILLIC_LETTERS + digits + PUNCTUATION

GROUPS = {
    "Все символы": SYMBOLS,
    "Цифры": digits,
    "A–Z": ascii_uppercase,
    "a–z": ascii_lowercase,
    "Знаки": PUNCTUATION,
}
LATIN_GROUPS = {**GROUPS, "Буквы": LATIN_LETTERS}
CYRILLIC_GROUPS = {"Все символы": CYRILLIC, "Буквы": CYRILLIC_LETTERS, "Цифры": digits, "Знаки": PUNCTUATION}

CASE_PAIRS = ("Zz", "Ss", "Cc", "Oo", "Vv", "Ww", "Xx")
CYRILLIC_PAIRS = tuple(c + c.lower() for c in "ОСКПШЩМНЖХИЛЦЭЮЯЪЫЬЙФЧ")
CASE_FOLD = {lower: upper for upper, lower in CASE_PAIRS}
FREE_SYMBOLS = "".join(label for label in SYMBOLS if label not in CASE_FOLD)

WRITING_GUIDES = (120.0, 203.2)
