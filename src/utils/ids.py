"""Readable participant and prosthesis identifiers.

The code keeps the original identifiers so that run contracts and fingerprints match the paper:

* prosthesis users are ``target_data1..3`` (from the archive folders ``data1..3``);
* prostheses are ``condition_1..3`` (from the subfolders ``target_data1..3``);
* unimpaired participants are ``source_<n>`` (from ``soft_subject_<n>``).

The documentation uses the short labels below.
"""

USER_ALIASES = {'T01': 'target_data1', 'T02': 'target_data2', 'T03': 'target_data3'}
PROSTHESIS_NAMES = {
    'condition_1': 'P1 - participant-owned prosthesis',
    'condition_2': 'P2 - Ossur Pro-Flex Pivot (laboratory)',
    'condition_3': 'P3 - PHHP pneumatic-hydraulic prototype (100 kPa)',
}


def resolve_user(name):
    """Accept T01/T02/T03, 1/2/3, or target_data1..3 and return the code identifier."""
    if name is None:
        return None
    key = str(name).strip()
    if key in USER_ALIASES:
        return USER_ALIASES[key]
    if key in USER_ALIASES.values():
        return key
    if key.isdigit() and 1 <= int(key) <= 3:
        return f'target_data{int(key)}'
    raise ValueError(f'Unknown prosthesis user {name!r}; use T01, T02 or T03.')


def short_user(code):
    for short, full in USER_ALIASES.items():
        if full == code:
            return short
    return code
