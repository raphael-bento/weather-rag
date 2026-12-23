"""Build the two question sets from the saved week of alerts (seed 42).

    python scripts/build_questions.py

eval/questions_search.json  118 questions about the area of one weather office
eval/questions_llm.json     40 questions about one NWS zone, checked by hand
Labels come from the alert's event type (eval/hazards.yaml) and the lifecycle rules,
never from a search result.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_live_alerts import ROOT, load, reference_live_ids

MARINE = {"AM", "AN", "GM", "LC", "LE", "LH", "LM", "LO", "LS", "PH", "PK", "PM", "PS", "PZ", "SL"}
UNCLEAR_TOGETHER = [{"flood", "coastal_flood"}, {"winter", "cold"}, {"winter", "fog"}, {"winter", "wind"},
                    {"beach", "coastal_flood"}, {"thunderstorm", "wind"}, {"fire", "wind"}]
STAMP = "20261222T233039Z"
SEED = 42
TIMES = [datetime(2026, 12, d, h, 30, tzinfo=timezone.utc) for d in range(18, 23) for h in (0, 6, 12, 18)]
NOT_COVERED = ["Which roads are closed near me right now?", "When will the electricity come back on?",
               "Are the schools closed today?", "Is my flight delayed?"]


class Data:
    def __init__(self):
        table = yaml.safe_load((ROOT / "eval/hazards.yaml").read_text())
        self.hazards = table["hazards"]
        self.templates = table["official_templates"]
        self.hazard_of = {e: h for h, d in self.hazards.items() for e in d["events"]}
        features = load("history", STAMP)
        self.alerts = {f["properties"]["id"]: f["properties"] for f in features}
        unknown = {p["event"] for p in self.alerts.values()} - self.hazard_of.keys() - set(table["not_scored"])
        if unknown:
            raise SystemExit(f"event types missing from hazards.yaml: {unknown}")
        self.zones, self.zone_name, self.seen = defaultdict(set), {}, defaultdict(set)
        for p in self.alerts.values():
            ugc, names = p["geocode"].get("UGC", []), p["areaDesc"].split("; ")
            self.zones[p["senderName"]].update(ugc)
            for z in ugc:
                self.seen[z].add(self.hazard(p["id"]))
            if len(ugc) == len(names):
                self.zone_name.update(zip(ugc, names))
        self.live = {t: sorted(reference_live_ids(features, t)) for t in TIMES}

    def hazard(self, alert_id):
        return self.hazard_of.get(self.alerts[alert_id]["event"])

    def labels(self, ids, hazard):
        """One NWS message can give several alerts with the same text: those are not counted as wrong."""
        correct = [i for i in ids if self.hazard(i) == hazard]
        texts = {self.alerts[i]["description"] for i in correct}
        wrong = [i for i in ids if self.hazard(i) not in (hazard, None) and self.alerts[i]["description"] not in texts]
        return {"correct": correct, "wrong": wrong, "not_scored": sorted(set(ids) - {*correct, *wrong})}


def search_questions(d, rng):
    options = defaultdict(lambda: defaultdict(list))
    for t in TIMES:
        by_office = defaultdict(list)
        for i in d.live[t]:
            by_office[d.alerts[i]["senderName"]].append(i)
        for office, ids in by_office.items():
            kinds = [d.hazard(i) for i in ids if d.hazard(i)]
            if len(kinds) >= 3 and len(set(kinds)) >= 2:
                for h in set(kinds):
                    if d.labels(ids, h)["wrong"]:
                        options[office][h].append((t, ids, len(kinds)))
    offices = sorted(o for o in options if len(options[o]) >= 2)
    rng.shuffle(offices)
    if len(offices) != 59:
        raise SystemExit(f"{len(offices)} offices qualify, 59 expected")
    tune, out, used = set(offices[30:]), [], Counter()
    for office in sorted(offices):
        for h in rng.sample(sorted(options[office]), 2):
            large = [o for o in options[office][h] if o[2] >= 6]
            t, ids, _ = rng.choice(large or options[office][h])
            n = used[h]
            used[h] += 1
            out.append({"id": f"A{len(out) + 1:03d}", "split": "tune" if office in tune else "test",
                        "office": office, "hazard": h, "time": t.isoformat(),
                        "official": d.templates[n % 3].format(names=d.hazards[h]["official"]),
                        "plain": d.hazards[h]["plain"][n % 3],
                        "zones": sorted(d.zones[office]), **d.labels(ids, h)})
    return out, tune


def llm_questions(d, tune, rng):
    options = defaultdict(list)
    for t in TIMES:
        by_zone = defaultdict(list)
        for i in d.live[t]:
            for z in set(d.alerts[i]["geocode"].get("UGC", [])):
                by_zone[z].append(i)
        for z, ids in sorted(by_zone.items()):
            office = d.alerts[ids[0]]["senderName"]
            kinds = {d.hazard(i) for i in ids}
            if office in tune or None in kinds or z not in d.zone_name:
                continue
            marine = z[:2] in MARINE
            for h in sorted(k for k in kinds if (k == "sea") == marine):
                options[h, "answer"].append((office, t, z, ids, len(kinds)))
            for h in sorted(d.seen[z] - kinds - {None}):
                if (h == "sea") == marine and not any({h, k} in UNCLEAR_TOGETHER for k in kinds):
                    options[h, "no_alert"].append((office, t, z, ids, len(kinds)))
            if not marine:
                options["any", "not_covered"].append((office, t, z, ids, len(kinds)))
    out, taken, used = [], set(), Counter()

    def add(kind, h, question):
        free = [o for o in options[h, kind] if o[0] not in taken]
        if not free:
            return False
        office = rng.choice(sorted({o[0] for o in free}))
        free = [o for o in free if o[0] == office]
        office, t, z, ids, _ = rng.choice([o for o in free if o[4] >= 2] or free)
        taken.add(office)
        labels = d.labels(ids, h) if kind == "answer" else {"correct": [], "wrong": ids, "not_scored": []}
        out.append({"id": None, "kind": kind, "office": office, "hazard": None if h == "any" else h,
                    "place": d.zone_name[z], "zones": [z], "time": t.isoformat(),
                    "question": question or d.hazards[h]["plain"][used[h] % 3], **labels})
        used[h] += 1
        return True

    rare_first = sorted(d.hazards, key=lambda h: (len({o[0] for o in options[h, "answer"]}), h))
    for h in rng.sample(rare_first, len(rare_first)):
        if sum(q["kind"] == "no_alert" for q in out) < 4:
            add("no_alert", h, None)
    while sum(q["kind"] == "answer" for q in out) < 32:
        added = False
        for h in rare_first:
            if sum(q["kind"] == "answer" for q in out) < 32:
                added |= add("answer", h, None)
        if not added:
            raise SystemExit("not enough offices for 32 questions with an answer")
    for question in NOT_COVERED:
        add("not_covered", "any", question)
    out.sort(key=lambda q: ("answer", "no_alert", "not_covered").index(q["kind"]))
    for n, q in enumerate(out, 1):
        q["id"] = f"B{n:02d}"
    return out


def main():
    d = Data()
    search, tune = search_questions(d, random.Random(SEED))
    llm = llm_questions(d, tune, random.Random(SEED))
    for name, rows in (("search", search), ("llm", llm)):
        (ROOT / f"eval/questions_{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    for split in ("tune", "test"):
        rows = [q for q in search if q["split"] == split]
        print(split, len(rows), dict(Counter(q["hazard"] for q in rows)),
              "scored alerts >5:", sum(len(q["correct"]) + len(q["wrong"]) > 5 for q in rows))
    print("llm", Counter(q["kind"] for q in llm), dict(Counter(q["hazard"] for q in llm)))


if __name__ == "__main__":
    main()
