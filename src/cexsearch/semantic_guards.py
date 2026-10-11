"""Versioned supplements to supplied validators; not standalone judge approval."""
from .prophecy_constraints import inspect_prophecy


def triangular_points_traversable(points):
    """Each move increases row by one and column by either zero or one.

    Both edge choices can be activated at finite cost. Thus sorted target points
    are traversable exactly when each adjacent delta satisfies 0 <= dc <= dr.
    """
    points = list(points)
    if not points or len(set(points)) != len(points):
        return False
    previous = (1, 1)
    for row, column in sorted(points):
        if not 1 <= column <= row <= 10**9:
            return False
        dr, dc = row-previous[0], column-previous[1]
        if not 0 <= dc <= dr:
            return False
        previous = row, column
    return True


def check_triangular_input(text):
    values = iter(map(int, text.split()))
    try:
        count = next(values)
        if not 1 <= count <= 10000:
            raise ValueError('test_count')
        total = 0
        for _ in range(count):
            n = next(values)
            total += n
            if not 1 <= n <= 200000 or total > 200000:
                raise ValueError('point_count')
            rows = [next(values) for _ in range(n)]
            columns = [next(values) for _ in range(n)]
            if not triangular_points_traversable(zip(rows, columns)):
                raise ValueError('points_not_traversable_or_invalid')
        if next(values, None) is not None:
            raise ValueError('trailing_tokens')
    except StopIteration as exc:
        raise ValueError('incomplete_input') from exc


def check_supplement(problem_id, text):
    """Return a supplement result, explicitly identifying unaudited tasks.

    A successful supplement still requires the original lexical/range validator.
    Nothing in the historical frozen execution harness imports this module.
    """
    if problem_id == '260_B':
        result = inspect_prophecy(text)
        return dict(covered=True, valid=result['valid'], reason=result['reason'])
    if problem_id == '1236_A':
        # The general contest domain allows multiple cases; submitted hacks do
        # not. Corrected counterexample protocols use the stated hack domain.
        try:
            count, a, b, c = map(int, text.split())
        except (ValueError, TypeError):
            return dict(covered=True, valid=False, reason='expected_one_stones_case')
        return dict(covered=True, valid=count == 1 and all(0 <= x <= 100 for x in (a, b, c)),
                    reason='single_case_hack_domain')
    if problem_id == '1506_F':
        try:
            check_triangular_input(text)
        except (ValueError, TypeError) as exc:
            return dict(covered=True, valid=False, reason=str(exc))
        return dict(covered=True, valid=True, reason='traversability_checked')
    if problem_id in {'331_D2', '147_B'}:
        try:
            n, bound = map(int, text.split()[:2])
        except (ValueError, TypeError):
            return dict(covered=True, valid=False, reason='missing_header')
        if problem_id == '331_D2':
            return dict(covered=True, valid=0 <= n <= 1000 and 1 <= bound <= 1000,
                        reason='D2_subproblem_bounds_only')
        return dict(covered=True, valid=1 <= n <= 300 and 0 <= bound <= n*(n-1)//2,
                    reason='official_room_and_door_bounds_only')
    return dict(covered=False, valid=None, reason='no_supplement_implemented')
