"""Within-word contexts. Silence is a separate HMM, never a lexical neighbour."""
BOUNDARY = -1


def isolated(phone):
    return BOUNDARY, phone, BOUNDARY


def expand_word(phones, sil_id):
    if not phones or any(p < 0 for p in phones):
        raise ValueError("invalid pronunciation")
    padded = [BOUNDARY, *phones, BOUNDARY]
    return [isolated(p) if p == sil_id else
            (BOUNDARY if left == sil_id else left, p, BOUNDARY if right == sil_id else right)
            for left, p, right in zip(padded, phones, padded[2:])]


def expand_words(words, sil_id):
    return [expand_word(word, sil_id) for word in words]


def encode_words(words, ids):
    return [[ids[ctx] for ctx in word] for word in words]
