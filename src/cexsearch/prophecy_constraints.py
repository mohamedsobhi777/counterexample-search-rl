"""Independent statement-level constraints for Codeforces 260B.

The supplied dataset validator omits the existence/unique-mode guarantee.
This audit helper does not modify any frozen historical judge.
"""
from collections import Counter
from datetime import date, timedelta
import re


def valid_dates():
    current = date(2013, 1, 1)
    end = date(2016, 1, 1)
    result = set()
    while current < end:
        result.add(current.strftime('%d-%m-%Y'))
        current += timedelta(days=1)
    return result


DATES = valid_dates()


def inspect_prophecy(text):
    # Match the historical harness's trailing-whitespace normalization only.
    value = text.rstrip()
    if not 1 <= len(value) <= 100000 or re.fullmatch(r'[0-9-]+', value) is None:
        return dict(valid=False, reason='lexical_or_length_constraint', counts={}, winners=[])
    counts = Counter(match.group(1) for match in re.finditer(r'(?=([0-9]{2}-[0-9]{2}-[0-9]{4}))', value)
                     if match.group(1) in DATES)
    maximum = max(counts.values(), default=0)
    winners = sorted(day for day, count in counts.items() if count == maximum)
    return dict(valid=len(winners) == 1,
                reason='valid' if len(winners) == 1 else ('no_valid_date' if not winners else 'tied_most_frequent_dates'),
                counts=dict(sorted(counts.items())), winners=winners)


def exhaustive_date_counts(text):
    """A second counting route enumerates every calendar date, including overlaps."""
    result = {}
    for pattern in sorted(DATES):
        start = 0
        count = 0
        while True:
            index = text.find(pattern, start)
            if index < 0:
                break
            count += 1
            start = index+1
        if count:
            result[pattern] = count
    return result
