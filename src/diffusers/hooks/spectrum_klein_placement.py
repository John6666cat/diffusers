"""Protection-first Klein Base 4B placement on a zero-based Euler grid."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Plan:
    N: int
    P: int                # clipped protection request; can overlap T
    T: int
    R: int
    forecast: tuple
    reason: str

    @property
    def K(self):
        return self.N - len(self.forecast)

    @property
    def real(self):
        skips = set(self.forecast)
        return tuple(i for i in range(self.N) if i not in skips)


def allocate(r, count):
    """Tapered squared-error allocation after two isolated predictions."""
    slots = r - count + 1
    rest = slots - 2
    assert rest > 0 and 2 <= count <= 2 + 2 * rest
    goals = [Fraction(2 * (count - 2) * j, rest * (rest + 1)) for j in range(1, rest + 1)]
    gaps = [0] * rest
    for _ in range(count - 2):
        # Lowest increase in squared loss, with a deterministic left tie-break.
        i = min((j for j in range(rest) if gaps[j] < 2), key=lambda j: (gaps[j] - goals[j], j))
        gaps[i] += 1
    return [1, 1] + gaps


def plan(n, *, in_domain=True, history_ok=True, benefit_ok=True):
    """Assumes a single-anchor dense predictor with no blending.
    The caller supplies model and solver eligibility; failed preconditions use full computation.
    """
    if type(n) is not int or not 1 <= n <= 80:
        raise ValueError('N must be an integer in [1,80]')
    p, t = min(n, 5 + (n + 4) // 9), min(n, 4)
    r = max(0, n - p - t)
    count = max(0, min((2 * r - 2) // 3, (4 * r + 40) // 9))
    for ok, reason in [(in_domain, 'outside_calibration'), (history_ok, 'history_unavailable'),
                       (benefit_ok, 'insufficient_benefit'), (n > 18, 'low_N'), (count >= 4, 'few_skips')]:
        if not ok:
            return Plan(n, p, t, r, (), reason)
    skips = []
    cursor = p
    for gap in allocate(r, count):
        skips.extend(range(cursor, cursor + gap))
        cursor += gap + 1
    assert cursor == n - t + 1 and len(skips) == count
    return Plan(n, p, t, r, tuple(skips), 'research_candidate')
