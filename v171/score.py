"""Score frozen predicted strings after all fresh inference has finished."""
import json
from statistics import mean, pstdev

from data171 import DEV_GROUPS, ROOT, RUN, digest, manifest, metrics, refs, write


def limits(values):
    return dict(mean=mean(values), minimum=min(values), maximum=max(values),
                population_sd=pstdev(values))


def main():
    lock = RUN / "selection.json"
    frozen = json.loads(lock.read_text())
    key = frozen["selected"]
    m = manifest("dev100")
    ids = [i for i, r in m.items() if r["script"] == "nastaliq" and r["group"] in DEV_GROUPS]
    files = [RUN / f"dev-{j}-predictions.json" for j in (1, 2, 3)]
    outputs = [json.loads(p.read_text()) for p in files]
    assert all(o["selection_sha256"] == digest(lock) and o["repeat"] == j
               for j, o in enumerate(outputs, 1))
    first = outputs[0]["predictions"]
    assert all(p.keys() == m.keys() for p in first.values())
    trials = [o["predictions"][key] for o in outputs]
    assert all(set(p) == set(ids) for p in trials[1:])
    ref = refs("dev100")
    prior = json.loads((ROOT / "v159/word_visual_predictions.json").read_text())["lexical"]
    assert set(ids) == set(prior) and len(ids) == 43
    baseline = metrics(ref, prior, ids)
    assert [baseline[k] for k in ("errors", "chars", "word_errors", "words")] == [273, 2258, 182, 493]
    splits = dict(dev43=ids, dev100=list(m))
    for script in sorted(set(row["script"] for row in m.values())):
        splits[script] = [i for i in m if m[i]["script"] == script]
    for g in sorted(DEV_GROUPS):
        splits["group_"+g] = [i for i in ids if m[i]["group"] == g]
    scores = {s: {k: metrics(ref, p, keys) for k, p in first.items()} for s, keys in splits.items()}
    measurements = [metrics(ref, p, ids) for p in trials]
    repeats = {k: limits([row[k] for row in measurements]) for k in ("CER", "WER")}
    repeats.update(per_run=measurements, identical=all(p[i] == first[key][i] for p in trials for i in ids))
    report = dict(selected=key, v159_cached_dev43=baseline, fresh=scores, repeats_dev43=repeats,
                  ids=splits, predictions_sha256=[digest(f) for f in files], selection_sha256=digest(lock))
    write(RUN / "report.json", report)
    print(json.dumps(dict(selected=key, cached=baseline, dev43=scores["dev43"],
                          dev100=scores["dev100"][key], repeats=repeats), indent=2))


if __name__ == "__main__":
    main()
