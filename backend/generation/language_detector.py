"""
Lightweight language detector.
No external models. Pure rule-based.
Returns: "hinglish" | "english"
"""

# Common Hinglish / Hindi words written in Roman script
_HINGLISH_MARKERS = {
    # affirmatives / negatives
    "ha", "haa", "haan", "nahi", "nai", "naa", "bilkul", "theek", "thik",
    # question words
    "kya", "kaise", "kab", "kyun", "kyunki", "kahan", "kitna", "kitne",
    # verbs / auxiliaries
    "hai", "hain", "tha", "thi", "ho", "kar", "karo", "karna", "karta",
    "karte", "kari", "raha", "rahi", "rahe", "dena", "lena", "milta",
    "milti", "chahiye", "sakta", "sakti", "sakte", "nahi", "wala", "wali",
    # pronouns / common nouns
    "mera", "meri", "mere", "mujhe", "main", "mai", "aap", "apna", "apni",
    "yeh", "ye", "woh", "wo", "iska", "uska", "unka", "hamara",
    # common words
    "aur", "bhi", "toh", "to", "par", "pe", "se", "ko", "ka", "ki", "ke",
    "mein", "me", "sirf", "bas", "abhi", "ab", "phir", "fir", "pls", "plz",
    "bata", "batao", "chahta", "chahti", "chahte", "kuch", "sab", "agar",
    "please", "jaldi", "slow", "band", "start", "nahi",
}

# Minimum fraction of tokens that must be Hinglish markers
_THRESHOLD = 0.20


def detect_language(text: str) -> str:
    """
    Returns 'hinglish' if >= 20% of tokens are Hinglish markers,
    otherwise returns 'english'.
    """
    tokens = text.lower().split()
    if not tokens:
        return "english"

    hits = sum(1 for t in tokens if t.strip("?!.,;:'\"") in _HINGLISH_MARKERS)
    ratio = hits / len(tokens)

    return "hinglish" if ratio >= _THRESHOLD else "english"