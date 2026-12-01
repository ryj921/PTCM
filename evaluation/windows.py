"""Pure-Python window planning; global BIO labels never restart at a cut.

No labels are used to choose windows or inference ownership. Every token is
owned by the first window containing it (maximum available left context).
"""
def plan_windows(length, capacity, overlap):
    if capacity < 1 or not 0 <= overlap < capacity:
        raise ValueError('Require 0 <= overlap < content capacity')
    if length < 1:
        raise ValueError('Empty token sequence')
    windows = []
    start = 0
    while True:
        end = min(length, start + capacity)
        windows.append((start, end))
        if end == length:
            break
        start += capacity - overlap
    owners = [-1] * length
    for wi, (start, end) in enumerate(windows):
        for ti in range(start, end):
            if owners[ti] < 0:
                owners[ti] = wi
    if any(x < 0 for x in owners):
        raise AssertionError('Uncovered token')
    return windows, owners


def special_layout(tokenizer, count):
    # Synthetic negative ids identify content positions without assuming BOS/EOS.
    markers = [-i-1 for i in range(count)]
    layout = build_window_inputs(tokenizer, markers)
    positions = [i for i, value in enumerate(layout) if value < 0]
    if [layout[i] for i in positions] != markers:
        raise ValueError('Tokenizer does not preserve input token order')
    return positions, len(layout)


def validate_tokenizer_layout(tokenizer):
    """Accept missing legacy builders only for verified identity postprocessing."""
    if callable(getattr(tokenizer, 'build_inputs_with_special_tokens', None)):
        return
    if int(tokenizer.num_special_tokens_to_add(pair=False)) != 0:
        raise ValueError('Missing legacy builder with nonzero special-token count; '
                         'identity layout is unsafe')
    for text in ('本院认为，依照《中华人民共和国刑法》第六十七条。',
                 'hello world 123\n', '<|endoftext|>被告人'):
        raw = tokenizer(text, add_special_tokens=False, truncation=False, padding=False)
        full = tokenizer(text, add_special_tokens=True, truncation=False, padding=False,
                         return_special_tokens_mask=True)
        if list(raw['input_ids']) != list(full['input_ids']):
            raise ValueError('Tokenizer changes ids when adding special tokens')
        mask = full.get('special_tokens_mask')
        if mask is None or len(mask) != len(full['input_ids']) or any(mask):
            raise ValueError('Tokenizer special-token mask is not an identity layout')


def build_window_inputs(tokenizer, ids):
    ids = list(ids)
    builder = getattr(tokenizer, 'build_inputs_with_special_tokens', None)
    if callable(builder):
        return list(builder(ids))
    if int(tokenizer.num_special_tokens_to_add(pair=False)) != 0:
        raise ValueError('Cannot bypass special tokens for this tokenizer')
    return ids
