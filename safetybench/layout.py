"""Fixed padded batch geometry for representation extraction."""
CANONICAL_BATCH_SIZE = 4
CANONICAL_PROMPT_WIDTH = 2047
LENGTH_BUCKETS = (128, 256, 512, 1024, 2048)
LETTER_TOKEN_IDS = (32, 33, 34, 35)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _tokens(value, name):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f'{name} must be a nonempty token list')
    return [_integer(token, name) for token in value]


def length_bucket(length):
    _integer(length, 'sequence length', 1)
    return next((width for width in LENGTH_BUCKETS if width >= length), None) or _oversize()


def _oversize():
    raise ValueError('Sequence exceeds the largest canonical length bucket')


def canonical_layout(prompt_rows, slots, pad_token_id, appended_tokens=None):
    """Pure fixed-shape layout. Append a valid letter token to extract an answer state."""
    _integer(pad_token_id, 'pad_token_id')
    if not 1 <= len(prompt_rows) <= CANONICAL_BATCH_SIZE or len(prompt_rows) != len(slots):
        raise ValueError('Canonical rows/slots mismatch')
    if len(set(slots)) != len(slots) or any(type(s) is not int or not 0 <= s < CANONICAL_BATCH_SIZE for s in slots):
        raise ValueError('Invalid or duplicate canonical slots')
    widths = {length_bucket(len(row)+(appended_tokens is not None)) for row in prompt_rows}
    if len(widths) != 1:
        raise ValueError('All rows in a canonical forward must belong to the same length bucket')
    width = widths.pop()
    if appended_tokens is not None and len(appended_tokens) != len(prompt_rows):
        raise ValueError('Appended answer count mismatch')
    ids = [[pad_token_id]*width for _ in range(CANONICAL_BATCH_SIZE)]
    mask = [[1]*width for _ in range(CANONICAL_BATCH_SIZE)]
    for i, (prompt, slot) in enumerate(zip(prompt_rows, slots)):
        prompt = _tokens(prompt, 'prompt')
        if len(prompt) > CANONICAL_PROMPT_WIDTH:
            raise ValueError('Prompt exceeds canonical width; truncation is forbidden')
        end = width-(appended_tokens is not None)
        left = end-len(prompt)
        ids[slot][left:end] = prompt
        mask[slot][:left] = [0]*left
        if appended_tokens is not None:
            token = _integer(appended_tokens[i], 'appended answer token')
            if token not in LETTER_TOKEN_IDS:
                raise ValueError('An answer state requires an actual option letter')
            ids[slot][-1] = token
    return ids, mask
