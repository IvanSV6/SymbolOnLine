"""Character inventories shared by the data builder and both inference backends."""
from string import digits

PUNCTUATION = """.,;:?!'"()%-@$<>"""
UPPERCASE = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
CYRILLIC_LETTERS = UPPERCASE + UPPERCASE.lower()
CYRILLIC = CYRILLIC_LETTERS + digits + PUNCTUATION
WRITING_GUIDES = (120.0, 203.2)
