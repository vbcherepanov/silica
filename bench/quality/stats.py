# Statistics for paired comparisons: exact McNemar test, task-clustered bootstrap, McNemar sample-size estimate, verdict line.
import math
import random
import statistics as st

ALPHA, POWER = 0.05, 0.8
BOOT_SEED = 12345


def mcnemar_exact(b, c):
    """Two-sided exact p-value on the discordant pairs (b: A pass & B fail, c: A fail & B pass)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cluster_bootstrap(clusters, n_boot=10000, seed=BOOT_SEED, level=0.95):
    """clusters: list of (total, count) per task. Statistic: sum(total) / sum(count); tasks are resampled with replacement.
    Returns (point, lo, hi); (nan, nan, nan) when there is no data."""
    if not clusters or sum(c for _, c in clusters) == 0:
        return (math.nan,) * 3
    point = sum(t for t, _ in clusters) / sum(c for _, c in clusters)
    rng = random.Random(seed)
    n = len(clusters)
    est = []
    for _ in range(n_boot):
        pick = [clusters[rng.randrange(n)] for _ in range(n)]
        cnt = sum(c for _, c in pick)
        if cnt:
            est.append(sum(t for t, _ in pick) / cnt)
    est.sort()
    lo = est[int((1 - level) / 2 * (len(est) - 1))]
    hi = est[int((1 + level) / 2 * (len(est) - 1))]
    return point, lo, hi


def pairs_needed(n_pairs, discordant, effect, alpha=ALPHA, power=POWER):
    """Total pairs needed to detect a paired accuracy difference of `effect` (a fraction, e.g. 0.02) with a McNemar test
    (Connor 1987), using the observed discordant fraction (floored at 1/n so a perfectly quiet sample does not claim zero)."""
    psi = max(discordant / n_pairs if n_pairs else 0.0, 1 / max(n_pairs, 1), effect)
    z = st.NormalDist().inv_cdf
    need = (z(1 - alpha / 2) * math.sqrt(psi) + z(power) * math.sqrt(psi - effect ** 2)) ** 2 / effect ** 2
    return math.ceil(need)


def verdict(b, c, n_pairs, effect_points=2.0, alpha=ALPHA):
    p = mcnemar_exact(b, c)
    if p < alpha:
        return "B better" if c > b else "B worse"
    need = pairs_needed(n_pairs, b + c, effect_points / 100)
    more = need - n_pairs
    if more <= 0:
        return f"no difference detected (a {effect_points:g}-point effect would already have been detected with 80 % power)"
    return f"no difference detected (would need about {more} more pairs to detect a {effect_points:g}-point effect)"
