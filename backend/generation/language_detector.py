"""
Lightweight language detector.
No external models. Pure rule-based.
Returns: "hinglish" | "english"
"""

# Hinglish / Hindi words written in Roman script.
# Words that are also common English words (to, me, main, start, slow,
# band, please, pe, ab, ...) are deliberately NOT listed: they caused
# plain English queries like "how to do recharge" to be flagged Hinglish.
_HINGLISH_MARKERS = {
    # affirmatives / negatives
    "haan", "haa", "nahi", "nai", "naa", "bilkul", "theek", "thik",
    # question words
    "kya", "kaise", "kab", "kyun", "kyunki", "kahan", "kitna", "kitne",
    # verbs / auxiliaries
    "hai", "hain", "tha", "thi", "karo", "karna", "karta", "karte",
    "kari", "karu", "kar", "raha", "rahi", "rahe", "dena", "lena",
    "milta", "milti", "chahiye", "sakta", "sakti", "sakte", "wala", "wali",
    "hua", "hui", "gaya", "gayi", "karein", "kijiye", "batao", "bata",
    # pronouns / common nouns
    "mera", "meri", "mere", "mujhe", "mai", "aap", "apna", "apni",
    "yeh", "woh", "iska", "uska", "unka", "hamara",
    # common words
    "aur", "bhi", "toh", "mein", "sirf", "bas", "abhi", "phir", "fir",
    "plz", "pls", "chahta", "chahti", "chahte", "kuch", "sab", "agar",
    "jaldi", "ka", "ki", "ke", "ko", "se",
}

# A message is Hinglish only if it has at least this many marker words
# AND they make up at least this fraction of the tokens.
_MIN_HITS = 1
_THRESHOLD = 0.25


def detect_language(text: str) -> str:
    """
    Returns 'hinglish' if the text has >= _MIN_HITS Hinglish marker words
    and they are >= 25% of tokens, otherwise returns 'english'.
    """
    tokens = text.lower().split()
    if not tokens:
        return "english"

    hits = sum(1 for t in tokens if t.strip("?!.,;:'\"") in _HINGLISH_MARKERS)
    ratio = hits / len(tokens)

    return "hinglish" if hits >= _MIN_HITS and ratio >= _THRESHOLD else "english"