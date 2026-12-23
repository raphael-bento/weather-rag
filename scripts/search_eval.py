"""Ranking, metrics and statistics for the search experiments. No I/O, no models."""
import math
import zlib

import numpy as np

HALF_LIVES = (15, 30, 60, 120, 360)
NONE, CURRENT = ("none", 0), ("add", 30)
# simplest first: ties within one standard error go to the earlier setting
RECENCY = [NONE, CURRENT, *(("add", h) for h in HALF_LIVES if h != 30), *(("multiply", h) for h in HALF_LIVES)]


def tie_break(alert_id):
    """Fixed order for equal scores that depends on neither label nor time."""
    return zlib.crc32(alert_id.encode())


def rank_alerts(chunk_scores, chunk_alert):
    """Alert ids by their best chunk. Chunks with score None were not returned by the search."""
    best = {}
    for score, alert in zip(chunk_scores, chunk_alert):
        if score is not None and score > best.get(alert, -math.inf):
            best[alert] = score
    return sorted(best, key=lambda a: (-best[a], tie_break(a)))


def bm25_scores(query_tokens, chunk_tokens, idf):
    """Qdrant's sparse dot product with IDF; None when no query word occurs in the chunk."""
    out = []
    for tokens in chunk_tokens:
        shared = [t for t in query_tokens if t in tokens]
        out.append(sum(query_tokens[t] * tokens[t] * idf[t] for t in shared) if shared else None)
    return out


def idf_table(all_chunk_tokens):
    df = {}
    for tokens in all_chunk_tokens:
        for t in tokens:
            df[t] = df.get(t, 0) + 1
    n = len(all_chunk_tokens)
    return {t: math.log((n - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}


def rrf_scores(score_lists, chunk_ids):
    """Reciprocal rank fusion as in Qdrant: 1 / (2 + position), summed over the lists."""
    fused = [None] * len(chunk_ids)
    for scores in score_lists:
        order = sorted((i for i, s in enumerate(scores) if s is not None),
                       key=lambda i: (-scores[i], tie_break(chunk_ids[i])))
        for pos, i in enumerate(order):
            fused[i] = (fused[i] or 0) + 1 / (2 + pos)
    return fused


def apply_recency(similarity, severity, age_min, setting):
    """Final score of each chunk for one recency setting."""
    kind, half_life = setting
    out = []
    for sim, sev, age in zip(similarity, severity, age_min):
        if sim is None:
            out.append(None)
            continue
        base = 0.6 * sim + 0.1 * sev
        decay = 2 ** (-age / half_life) if half_life else 0
        out.append(base + 0.3 * decay if kind == "add" else base * (0.7 + 0.3 * decay) if kind == "multiply" else base)
    return out


def ndcg(ranking, correct, k=5):
    gain = sum(1 / math.log2(pos + 2) for pos, a in enumerate(ranking[:k]) if a in correct)
    return gain / sum(1 / math.log2(pos + 2) for pos in range(min(k, len(correct))))


def metrics(ranking, correct, ended, age_h, n_live):
    """`ranking` without unscored alerts. Missing positions count as wrong."""
    first = next((pos for pos, a in enumerate(ranking) if a in correct), None)
    top = ranking[:8]
    return {
        "ndcg5": ndcg(ranking, correct),
        "precision5": sum(a in correct for a in ranking[:5]) / 5 if n_live > 5 else None,
        "mrr": 0.0 if first is None else 1 / (first + 1),
        "ended_share8": sum(a in ended for a in top) / len(top) if top else 0.0,
        "oldest_h8": max((age_h[a] for a in top), default=None),
    }


def random_ndcg(alerts, correct, rng, repeats=200):
    alerts = list(alerts)
    return float(np.mean([ndcg([alerts[i] for i in rng.permutation(len(alerts))], correct) for _ in range(repeats)]))


def office_bootstrap(values, offices, samples=10_000, seed=42):
    """Mean, 95% interval and standard error, resampling whole offices."""
    values, offices = np.asarray(values, float), np.asarray(offices)
    names = np.unique(offices)
    sums = np.array([values[offices == o].sum() for o in names])
    counts = np.array([(offices == o).sum() for o in names])
    draw = np.random.default_rng(seed).integers(0, len(names), (samples, len(names)))
    means = sums[draw].sum(1) / counts[draw].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "se": float(means.std(ddof=1)),
            "n": len(values), "offices": len(names), "no_difference": int((np.abs(values) < 1e-12).sum())}


def verdict(ci):
    return "helps" if ci["low"] > 0 else "hurts" if ci["high"] < 0 else "no clear difference"


def pick_simplest(scores, offices, order):
    """First setting in `order` that is within one standard error of the best one."""
    best = max(order, key=lambda s: np.mean(scores[s]))
    for s in order:
        gap = office_bootstrap(np.subtract(scores[best], scores[s]), offices)
        if gap["mean"] <= gap["se"]:
            return s, best
    return best, best
