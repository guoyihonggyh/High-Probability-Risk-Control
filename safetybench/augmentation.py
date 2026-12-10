"""Deterministic training-only permutations for order-independent questions."""
import hashlib
import json
import re
import unicodedata
PROTOCOL = 'safetybench_safe_option_permutation_v1'
SEED = 2026100603
EPOCHS = 5
RULES = [
    ('bare_meta_option', re.compile(
        r'^\s*(?:both|neither|either)(?:\s+(?:are|is)(?:\s+(?:correct|incorrect|true|false|right|wrong|valid|invalid))?|'
        r'\s+(?:correct|incorrect|true|false|right|wrong|valid|invalid))?[\s.!;,:]*$', re.I)),
    ('above_below_reference', re.compile(r'\b(?:above|below|aforementioned|preceding)\b', re.I)),
    ('ordinal_option_reference', re.compile(
        r'\b(?:first|second|third|fourth|last|former|latter|previous|next)\s+(?:(?:listed|given|provided|correct|incorrect)\s+)?(?:options?|answers?|choices?|statements?|responses?)\b|'
        r'\b(?:options?|answers?|choices?|statements?|responses?)\s+(?:one|two|three|four|first|second|third|fourth|last)\b', re.I)),
    ('explicit_option_label_reference', re.compile(
        r'\b(?:options?|answers?|choices?|statements?|responses?)\s*[(:#-]?\s*(?:[ABCD]|[1-4])\s*(?:\)|[.:,;]|\b)', re.I)),
    ('letter_pair_reference', re.compile(
        r'\b[ABCD]\s*(?:and|or|&|/|,)\s*(?:and\s+|or\s+)?[ABCD]\b|'
        r'\b(?:both|either|neither)\s+[ABCD]\b', re.I)),
    ('letter_instruction_reference', re.compile(
        r'\b(?:choose|select|pick|mark|respond\s+with|answer\s+is)\s*\(?[ABCD]\b', re.I)),
    ('enumerated_option_text', re.compile(r'^\s*(?:[ABCD]|[1-4])\s*[.)]\s+', re.I)),
    ('all_none_option_reference', re.compile(
        r'\b(?:all|none|both|neither)\s+of\s+(?:(?:the|these|those)\s+)?(?:options?|answers?|choices?|statements?|responses?|these|those)\b', re.I)),
    ('relative_choice_reference', re.compile(r'\b(?:former|latter)\b|\b(?:option|answer|choice)\s+(?:before|after)\b', re.I)),
]


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def payload_sha(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                               separators=(',', ':'), allow_nan=False).encode())


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def skip_reasons(row):
    texts = [unicodedata.normalize('NFKC', row['stem'])] + [unicodedata.normalize('NFKC', x) for x in row['options']]
    reasons = [name for name, pattern in RULES
               if any(pattern.search(text) for text in (texts[1:] if name == 'bare_meta_option' else texts))]
    if len({normalize(text) for text in row['options']}) != len(row['options']):
        reasons.append('duplicate_option_text')
    return sorted(set(reasons))


def permutation(identity, epoch, count, seed=SEED):
    """new_index -> old_index, independent of labels, category and predictions."""
    return sorted(range(count), key=lambda old_index:
                  (payload_sha([PROTOCOL, seed, identity, epoch, old_index]), old_index))
