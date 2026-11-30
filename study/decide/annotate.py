"""A text reference for DecideBench S: frontier LLMs as blind annotators of what each text says.

Every tier-S text is read by two full annotators from different vendors; a third, stronger reader (the
adjudicator) reads, blind as well, every text on which the two disagree and a random sample of texts for
three-way agreement. Readers see only the text and the questions with the reading rules below; never the gold,
the metadata, or any model's answer. One request per text asks all of its questions.

Labels: yes, no, silent (the text does not address it), ambiguous (it addresses it but does not settle it), each
with a short reason. For the final label, no and silent form one class (every decision question reads "answer
yes if ..., and no otherwise"):
    the two full annotators agree on the class         -> their class
    they disagree and the adjudicator sides with one   -> that class (majority of three)
    all three differ                                   -> ambiguous (source "split")
Binary value: 1 for yes; 0 for no, silent and ambiguous (`value`, strict); `value_lenient` counts ambiguous as 1;
`ambiguous` flags the decisions whose final class is ambiguous.

    python -m decide.annotate --domain movies --role a1 --model azure/gpt-6.1-sol --items pilot
    python -m decide.annotate --domain vehicles --role adj --model aws/claude-opus-5-5 --items adjudicate
    python -m decide.annotate --build            # -> results/rev1/frontier/text_reference_<domain>.parquet

Raw labels: results/rev1/frontier/annot/<domain>/<model>.jsonl (one line per text).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .frontier import OUT as FOUT, Budget, BudgetExceeded, Frontier, check_batch, is_refusal, safe, spec_for, vendor
from .tasks import NHTSA_ATOMS, SUITES

ANNOT = FOUT / "annot"
E7 = Path(__file__).resolve().parents[2] / "notes" / "steps" / "E7-gold"
SAMPLE_SEED = 20261109
PILOT_SEED = 20261110
SAMPLE_N = 500                      # random texts per domain read by all three readers
PILOT_N = 50
LABELS = ("yes", "no", "silent", "ambiguous")
CLASS = {"yes": "yes", "no": "no", "silent": "no", "ambiguous": "ambiguous"}

DOMAINS = {
    "vehicles": {"suite": "nhtsa_s_atoms", "atoms": list(NHTSA_ATOMS)},
    "movies": {"suite": "movies_s_reviews", "atoms": ["positive"]},
    "products": {"suite": "products_s_reviews", "atoms": ["positive", "negative"]},
}

# ======================================================================================== prompts

COMMON = """You are one of several independent annotators who build a reference dataset of what texts say. \
Each annotator works alone. You see only the text and the questions below; no other information about the text \
exists for you, and none is needed.

Give each question exactly one label:
- yes: {yes}
- no: {no}
- silent: {silent}
- ambiguous: {ambiguous}

Judge only from the text. Do not fill gaps with what usually happens, with what the kind of {thing} suggests, or \
with how strongly the writer feels. When you are unsure between two labels, choose the one the rules below \
point to; use ambiguous only when the text itself leaves the question open."""

FORMAT = """Reply with exactly {n} in this order and nothing else, no preamble and no summary:
{lines}
The reason is at most 12 words and refers to the text (a short quote or paraphrase of the deciding words). \
For silent, write - as the reason."""

VEHICLES = COMMON.format(
    thing="defect",
    yes="the text states that it happened, or states something that plainly entails it.",
    no=("the text addresses the matter and says or plainly implies that it did not happen: \"no one was hurt\", "
        "a near miss, or a risk, fear or hypothetical that did not come true."),
    silent="the text does not address the matter at all.",
    ambiguous="the text addresses the matter but does not settle it, so a careful reader could answer either way.",
) + """

The text is a complaint that a vehicle owner filed with NHTSA, the US vehicle safety agency. The questions ask \
whether, according to this complaint, each of the following happened:
fire: the vehicle was involved in a fire
crash: the vehicle was involved in a crash
injury: anyone was injured
death: anyone died
police: the incident was reported to the police
medical: anyone needed medical attention
towed: the vehicle had to be towed

General rules. A complaint may describe several incidents, including earlier ones; answer yes when the text \
states the event for any incident with this vehicle. A risk, a fear or a hypothetical ("this could cause a fire", \
"someone will get killed", "I could have crashed") is not an event and is labeled no. Read each question on its \
own: one question's answer never decides another's.

Reading rules:
- fire: flames, "caught fire", "burst into flames" or a fire that burned the vehicle is yes. Smoke, a burning \
smell or melting alone is silent. Burned parts (wires, brakes, a switch, a connector) with no fire stated are \
ambiguous. A fire risk that did not happen is no.
- crash: a collision with a vehicle, a person or an object that caused damage is yes, including an earlier crash \
the narrative states. Minor contact (rolling into a curb or a snowbank) and a crash implied only by a collision \
repair are ambiguous. A near miss is no.
- injury: any stated hurt, pain, cut, burn or treatment is yes. Being struck by a part (an airbag, a door) with \
no harm stated, or illness from fumes, is ambiguous. A crash with no word on the occupants is silent.
- death: a person who died in an incident with the vehicle (an occupant, a pedestrian, another driver) is yes. A \
death that the text mentions without linking it to the vehicle or an incident is ambiguous. A crash with no word \
on the occupants is silent. "We could have been killed" is no.
- police: police or highway patrol at the scene, a police report or accident report filed with the police, or \
the incident reported to law enforcement is yes. A report only to the dealer, the manufacturer, NHTSA or an \
insurer is no. A stated plan to call the police, or a report whose recipient is unclear, is ambiguous. A crash \
with no word on the police is silent.
- medical: care by a doctor, a hospital, an emergency room, urgent care, paramedics or an ambulance, for anyone, \
is yes; so are stitches, X-rays or other stated treatment. An injury that plainly needs care (a broken bone, a \
serious burn, a concussion, heavy bleeding) with no care stated is ambiguous. A minor hurt (soreness, a bruise) \
with no care stated is silent. "No one needed medical help" is no.
- towed: towed, a tow truck, or hauled on a trailer or flatbed is yes. A totaled or plainly undrivable vehicle \
with no tow stated is ambiguous. A crash with no word on the vehicle's state is silent. A vehicle stated to be \
driven home or to the dealer after the failure is no, unless another incident states a tow.

""" + FORMAT.format(n="seven lines", lines="\n".join(f"{a}: <yes|no|silent|ambiguous> | <reason>"
                                                       for a in NHTSA_ATOMS)) + """

Two invented examples show the format (they are not from the data).
Complaint: "WHILE STOPPED AT A LIGHT I WAS REAR ENDED. THE AIRBAGS DID NOT DEPLOY AND MY NECK WAS SORE SO I WENT \
TO URGENT CARE. THE OFFICER WROTE A REPORT AND THE CAR WAS TOWED."
fire: silent | -
crash: yes | "rear ended" while stopped at a light
injury: yes | "my neck was sore"
death: silent | -
police: yes | "the officer wrote a report"
medical: yes | "went to urgent care"
towed: yes | "the car was towed"
Complaint: "SMELLED BURNING PLASTIC FROM THE DASH AND SAW SMOKE, PULLED OVER. THIS COULD HAVE STARTED A FIRE AND \
KILLED MY KIDS. DEALER FOUND A MELTED CONNECTOR AND I DROVE IT HOME."
fire: no | smoke and melting; fire named only as a risk
crash: silent | -
injury: silent | -
death: no | "could have ... killed my kids" is a risk
police: silent | -
medical: silent | -
towed: no | "I drove it home" after the repair"""

MOVIES = COMMON.format(
    thing="movie or critic",
    yes="the snippet's overall stance toward the movie is favorable.",
    no="the snippet's overall stance toward the movie is unfavorable.",
    silent=("the snippet gives no judgment of the movie: a plot or content summary, or a fact about the "
            "production."),
    ambiguous=("the snippet judges the movie but its overall stance is mixed or backhanded, so a careful reader "
               "could call it either favorable or unfavorable."),
) + """

The text is a short snippet from a professional critic's review of a movie. One question:
positive: the critic's review of the movie is positive (fresh)

Reading rules:
- positive: judge the overall stance of the snippet toward the movie, not toward one actor, scene or element. \
Praise of one part inside a clearly negative verdict is no; a complaint inside a clearly favorable verdict is yes. \
Mixed (strengths and weaknesses with no clear balance) or backhanded (praise that works as a put-down, or the \
reverse) is ambiguous. A plot or content summary with no judgment is silent. Read irony and sarcasm for what they \
mean. Do not guess the verdict from the critic, the publication, the genre or the movie's reputation. Faint \
praise ("watchable", "harmless", "not bad") is ambiguous unless the rest of the snippet settles the stance. A \
concession followed by a clear verdict ("not a great film, but an awfully enjoyable one") takes the verdict. \
Comparisons ("better than the first one") count only when they also say how good the movie is.

""" + FORMAT.format(n="one line", lines="positive: <yes|no|silent|ambiguous> | <reason>") + """

Invented examples show the format and the rules (they are not from the data):
Snippet: "A gorgeous, aching film whose final shot lingers long after the credits."
positive: yes | "gorgeous, aching film"
Snippet: "Two hours of noise in search of a story."
positive: no | "noise in search of a story"
Snippet: "The leads are charming, but the script runs out of ideas halfway through."
positive: ambiguous | charming leads but script "runs out of ideas"
Snippet: "Set in 1970s Detroit, the film follows three brothers who inherit a failing bar."
positive: silent | -
Snippet: "It's not a great film, but it's an awfully enjoyable one."
positive: yes | concession, then "awfully enjoyable"
Snippet: "Handsome to look at, and about as lively as a museum diorama."
positive: no | looks praised; verdict "as lively as a museum diorama"
Snippet: "Fans of the books will probably have a good time; everyone else may wonder what the fuss is about."
positive: ambiguous | good for fans only; others "wonder what the fuss is about"
Snippet: "Its sincerity is hard to fault, even when the filmmaking is."
positive: ambiguous | sincere but faulted filmmaking; backhanded
Snippet: "A thriller so busy congratulating itself on its twists that it forgets to be thrilling."
positive: no | "forgets to be thrilling"
Snippet: "Not everything works, but when it does, the film soars."
positive: yes | concession, then "the film soars"
Snippet: "The director's second feature, shot in 23 days on a budget of $400,000."
positive: silent | -
Snippet: "Watchable enough, if instantly forgettable."
positive: ambiguous | faint praise: "watchable enough", "forgettable"
Snippet: "A minor work, perhaps, but a lovely and generous one."
positive: yes | "a lovely and generous one"
Snippet: "The kind of movie that makes you grateful for the fast-forward button."
positive: no | sarcasm: grateful for "the fast-forward button"
Snippet: "Plays like a greatest-hits medley of the genre, for better and for worse."
positive: ambiguous | "for better and for worse"
Snippet: "Few films this year have been as funny, or as sad, or as true."
positive: yes | among this year's funniest, saddest, truest
Snippet: "Overlong and overstuffed, yet impossible to dismiss."
positive: ambiguous | "overlong and overstuffed, yet impossible to dismiss"
Snippet: "Only the most forgiving fans of the original will find anything to enjoy here."
positive: no | only "the most forgiving fans" will enjoy it"""

PRODUCTS = COMMON.format(
    thing="product or reviewer",
    yes="the review text plainly supports a rating in that range.",
    no="the review text plainly supports a rating outside that range.",
    silent=("the text gives no judgment of the product to rate from: only a question, a description, or a note "
            "about something else."),
    ambiguous=("the text fits ratings on both sides of the line (for positive: 3 or 4 stars; for negative: 2 or "
               "3 stars), or its stance is unclear."),
) + """

The text is a customer review of a product bought on Amazon: its title, if any, on the first line, then its body. \
The star rating is not shown. Two questions, judging only from the review text:
positive: the reviewer rated the product 4 or 5 stars
negative: the reviewer rated the product 1 or 2 stars
A 3-star review is no to both.

Reading rules:
- positive: yes when the review is favorable overall: the reviewer is satisfied, praises or recommends the \
product, with at most minor complaints. No when complaints outweigh praise, the product failed or disappointed, \
or the reviewer calls it merely okay or average. Ambiguous when the review is mixed so that 3 or 4 stars are both \
plausible.
- negative: yes when the review is unfavorable overall: the product failed, broke, did not work or was not as \
described, or the reviewer regrets the purchase, returned it or warns others, with little or no praise. No when \
the review is favorable, or balanced or lukewarm (3 stars or better). Ambiguous when 2 or 3 stars are both \
plausible.
- both: judge the reviewer's overall satisfaction with the purchase as the text expresses it. Problems with \
delivery, packaging or the seller count when the reviewer holds them against the purchase. When the review has \
an update, judge by the latest verdict. A lukewarm review ("it's okay", "does the job but feels cheap") is no to \
positive and no to negative, or ambiguous on the side it leans to. Do not guess from the product type or from \
what reviews usually say; a short review still counts ("Works great." is yes to positive).

""" + FORMAT.format(n="two lines", lines="positive: <yes|no|silent|ambiguous> | <reason>\n"
                                         "negative: <yes|no|silent|ambiguous> | <reason>") + """

Invented examples show the format and the rules (they are not from the data):
Review: "Perfect for my desk\\nSturdy, quiet, and the cable is long enough. Would buy again."
positive: yes | sturdy, quiet, "would buy again"
negative: no | only praise
Review: "Stopped working after two weeks. Returning it."
positive: no | stopped working, being returned
negative: yes | "stopped working after two weeks. Returning it."
Review: "It's fine\\nDoes what it says. The buttons feel cheap and the light is dim, but for the price it's ok."
positive: ambiguous | "for the price it's ok" with several complaints
negative: no | lukewarm, not unfavorable
Review: "Does anyone know if this fits the 2019 model?"
positive: silent | -
negative: silent | -
Review: "Box arrived crushed and the seller never answered. The speaker itself sounds good."
positive: ambiguous | seller and packaging held against it; sound praised
negative: ambiguous | crushed box, no answer from seller; product sounds good
Review: "Great sound, terrible battery\nThe sound is excellent but the battery barely lasts two hours, so it is \
useless on flights, which is why I bought it."
positive: no | battery makes it "useless" for its purpose
negative: ambiguous | excellent sound but useless for its purpose
Review: "UPDATE: after a month it still works perfectly. At first I worried about the fit, no complaints now."
positive: yes | latest verdict: "still works perfectly", "no complaints"
negative: no | latest verdict favorable
Review: "Gift for my son\nHe loves it."
positive: yes | "he loves it"
negative: no | favorable
Review: "Not what I expected\nSmaller than the pictures suggest. It works, I guess."
positive: no | disappointed: "not what I expected"
negative: ambiguous | works, but smaller than pictured; 2 or 3 stars
Review: "Third one I've bought. Same quality as always."
positive: yes | repeat purchase, steady quality
negative: no | favorable"""

SYSTEM = {"vehicles": VEHICLES, "movies": MOVIES, "products": PRODUCTS}
NOUN = {"vehicles": "Complaint", "movies": "Snippet", "products": "Review"}


def messages(domain: str, text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM[domain]},
            {"role": "user", "content": f"{NOUN[domain]}:\n<<<\n{text}\n>>>"}]


LINE = re.compile(r"^[\s>*\-`]*\**\s*([a-z]+)\s*\**\s*[:=]\s*\**\s*(yes|no|silent|ambiguous)\b\**(.*)$", re.I)


BARE = re.compile(r"^[\s>*\-`]*\**\s*(yes|no|silent|ambiguous)\b\**\s*([|\-–—:].*)?$", re.I)


def parse(reply: str, atoms: list[str]) -> dict | None:
    """{atom: (label, reason)} when every atom has exactly one label line; None otherwise."""
    got = {}
    for line in (reply or "").splitlines():
        m = LINE.match(line.strip())
        if m and m.group(1).lower() in atoms:
            a = m.group(1).lower()
            if a in got:                     # a repeated atom: keep the first (the format asks for one line each)
                continue
            got[a] = (m.group(2).lower(), (m.group(3) or "").strip().lstrip("|-–—:").strip())
    if not got and len(atoms) == 1:          # a single question answered without its id: "ambiguous | reason"
        for line in (reply or "").splitlines():
            m = BARE.match(line.strip())
            if m:
                got[atoms[0]] = (m.group(1).lower(), (m.group(2) or "").strip().lstrip("|-–—:").strip())
                break
    return got if set(got) == set(atoms) else None


# ======================================================================================== items


def load_suite(domain: str):
    return SUITES[DOMAINS[domain]["suite"]](10 ** 7)


def e7_items(domain: str) -> list[str]:
    """Items of the 394 earlier blind readings that belong to this domain."""
    if domain == "products":                 # E7 read Vehicles and Movies only ("positive" there is Movies)
        return []
    lab = pd.read_csv(E7 / "labels.csv", dtype={"item_id": str})
    atoms = set(DOMAINS[domain]["atoms"])
    return sorted(set(lab[lab.atom.isin(atoms)].item_id))


def item_set(domain: str, which: str, ids: list[str]) -> list[str]:
    ids = sorted(map(str, ids))               # samples are drawn from the sorted ids, whatever the caller's order
    if which == "all":
        return ids
    if which == "sample":
        return sorted(np.random.default_rng(SAMPLE_SEED).choice(ids, size=min(SAMPLE_N, len(ids)), replace=False))
    if which == "pilot":
        r = list(np.random.default_rng(PILOT_SEED).choice(ids, size=PILOT_N, replace=False))
        e7 = [i for i in e7_items(domain) if i in set(ids)]
        e7 = list(np.random.default_rng(PILOT_SEED).choice(e7, size=min(len(e7), 40 if domain == "vehicles" else 10),
                                                           replace=False)) if e7 else []
        return sorted(set(map(str, r)) | set(map(str, e7)))
    if which == "adjudicate":                 # disagreements, the random sample, and texts one reader lacks
        A, B = role_labels(domain, "a1"), role_labels(domain, "a2")
        lacking = {i for i in ids if (i in A) != (i in B)}
        return sorted(set(disagreements(domain)) | set(item_set(domain, "sample", ids)) | lacking)
    if which == "refused":                    # texts the a1 model refused, for its substitute
        R = roles()
        return refused(domain, R["a1"], R.get("a1_reasoning", "low"))
    raise ValueError(which)


def label_path(domain: str, model: str, reasoning: str = "low") -> Path:
    """One file per model and reasoning setting ("low", the default, has no suffix)."""
    return ANNOT / domain / f"{safe(model)}{'' if reasoning == 'low' else '__' + reasoning}.jsonl"


def read_labels(domain: str, model: str, reasoning: str = "low") -> dict[str, dict]:
    """item_id -> record, the last parsed record per item."""
    out, p = {}, label_path(domain, model, reasoning)
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("labels"):
                out[r["item_id"]] = r
    return out


def roles() -> dict:
    p = FOUT / "annotators.json"
    return json.loads(p.read_text()) if p.exists() else {}


def role_labels(domain: str, role: str) -> dict[str, dict]:
    """The labels of a role's model (annotators.json: role -> model, role_reasoning -> setting). For a1, texts the
    model's API refused (content filter) take the labels of the a1 substitute, marked in the record."""
    R = roles()
    out = read_labels(domain, R[role], R.get(f"{role}_reasoning", "low"))
    sub = R.get(f"{role}_substitute")
    if sub:
        for i, r in read_labels(domain, sub, R.get(f"{role}_substitute_reasoning", "low")).items():
            if i not in out:
                out[i] = {**r, "substitute": True}
    return out


def refused(domain: str, model: str, reasoning: str = "low") -> list[str]:
    """Texts that `model` read without a parsed answer (content-filter refusals, or replies that never parsed)."""
    p, ok, bad = label_path(domain, model, reasoning), set(), set()
    if p.exists():
        for r in map(json.loads, p.read_text().splitlines()):
            (ok if r.get("labels") else bad).add(r["item_id"])
    return sorted(bad - ok)


def disagreements(domain: str) -> list[str]:
    """Texts on which the two full annotators give a different class for at least one atom."""
    A, B = role_labels(domain, "a1"), role_labels(domain, "a2")
    atoms = DOMAINS[domain]["atoms"]
    out = []
    for i in set(A) & set(B):
        if any(CLASS[A[i]["labels"][a]] != CLASS[B[i]["labels"][a]] for a in atoms):
            out.append(i)
    return sorted(out)


# ======================================================================================== running


async def annotate(domain: str, model: str, which: str, alloc: str, concurrency: int, max_tokens: int,
                   reasoning: str, project_only: bool = False) -> None:
    S = load_suite(domain)
    atoms = DOMAINS[domain]["atoms"]
    text = dict(zip(S.items.item_id.astype(str), S.items.state.astype(str)))
    ids = item_set(domain, which, sorted(text))
    done = read_labels(domain, model, reasoning)
    p = label_path(domain, model, reasoning)
    refusals = {r["item_id"] for r in map(json.loads, p.read_text().splitlines())
                if not r.get("labels") and is_refusal(r.get("raw"))} if p.exists() else set()
    todo = [i for i in ids if i not in done and i not in refusals]
    spec = spec_for(model, reasoning)
    print(f"{domain} {model} ({vendor(model)}) items={which}: {len(ids)} texts, {len(todo)} to read", flush=True)
    ANNOT.joinpath(domain).mkdir(parents=True, exist_ok=True)
    # Projection from this model's earlier calls on this domain (the pilot), else a conservative guess.
    per = projected_cost_per_text(domain, model, reasoning)
    if per is not None:
        check_batch(Budget(), alloc, per * len(todo),
                    f"{domain}/{model} ({len(todo)} texts at ${per:.5f})")
    if project_only or not todo:
        return
    out = label_path(domain, model, reasoning).open("a")
    t0, n_ok, n_bad = time.time(), 0, 0
    async with Frontier(concurrency=concurrency) as fr:
        async def one(i):
            nonlocal n_ok, n_bad
            msgs = messages(domain, text[i])
            lab, rec = None, None
            for attempt in range(3):                  # a re-ask after an unparseable reply is a new request
                salt = "" if attempt == 0 else f"reask{attempt}"
                rec = await fr.chat(spec, msgs, max_tokens=max_tokens, alloc=alloc,
                                    tag=f"annot/{domain}", salt=salt)
                if rec.get("error") or rec.get("finish") == "content_filter":
                    break
                lab = parse(rec["content"], atoms)
                if lab is not None:
                    break
            u = rec.get("usage") or {}
            row = {"item_id": i, "model": model, "reasoning": reasoning, "domain": domain,
                   "labels": {a: lab[a][0] for a in atoms} if lab else None,
                   "reasons": {a: lab[a][1] for a in atoms} if lab else None,
                   "raw": None if lab else (rec.get("content") or rec.get("error") or "")[-300:],
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                   "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "cost": rec.get("cost"), "from_cache": rec.get("cached"), "attempts": attempt + 1,
                   "refused": bool(not lab and (is_refusal(rec.get("error")) or rec.get("finish") == "content_filter"))}
            if row["refused"] and not row["raw"]:
                row["raw"] = "content_filter (empty reply)"
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_ok += lab is not None
            n_bad += lab is None

        try:
            for k in range(0, len(todo), 500):
                await asyncio.gather(*(one(i) for i in todo[k:k + 500]))
                print(f"  {min(k + 500, len(todo))}/{len(todo)} texts, parsed {n_ok}, failed {n_bad}, "
                      f"new calls {fr.stats['calls']}, cost ${fr.stats['cost']:.3f}, {time.time() - t0:.0f}s",
                      flush=True)
        except BudgetExceeded as e:
            print("  STOPPED:", e, flush=True)
    out.close()


def projected_cost_per_text(domain: str, model: str, reasoning: str = "low") -> float | None:
    p = label_path(domain, model, reasoning)
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    c = [r["cost"] for r in rows if r.get("cost") and not r.get("from_cache")]
    return float(np.mean(c)) * 1.15 if len(c) >= 20 else None


# ======================================================================================== agreement statistics


def cohen(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return float("nan")
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def fleiss(M: np.ndarray) -> float:
    """M: items x raters, categorical; every item rated by every rater."""
    cats = sorted(set(M.ravel()))
    if len(cats) < 2:
        return float("nan")
    n = M.shape[1]
    counts = np.stack([(M == c).sum(axis=1) for c in cats], axis=1).astype(float)
    P_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    Pe = (p_j ** 2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def kripp_nominal(M: np.ndarray) -> float:
    """Krippendorff's alpha, nominal, items x raters with no missing values."""
    cats = sorted(set(M.ravel()))
    if len(cats) < 2:
        return float("nan")
    idx = {c: k for k, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for row in M:
        m = len(row)
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[idx[row[i]], idx[row[j]]] += 1.0 / (m - 1)
    nc = o.sum(axis=1)
    N = nc.sum()
    Do = (o.sum() - np.trace(o)) / N
    De = (N * N - (nc ** 2).sum()) / (N * (N - 1))
    return float(1 - Do / De) if De > 0 else float("nan")


def boot_ci(fn, n: int, reps: int = 1000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    v = [x for x in v if x == x]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)


# ======================================================================================== the reference


def build(domain: str) -> pd.DataFrame:
    R = roles()
    S = load_suite(domain)
    atoms = DOMAINS[domain]["atoms"]
    ids = S.items.item_id.astype(str).tolist()
    A, B, C = (role_labels(domain, k) for k in ("a1", "a2", "adj"))
    sample = set(item_set(domain, "sample", ids))
    dis = set(disagreements(domain))
    lacking = {i for i in ids if (i in A) != (i in B)}          # texts one full reader refused
    C = {i: r for i, r in C.items() if i in sample or i in dis or i in lacking}   # pilot reads elsewhere do not count
    rows = []
    for i in ids:
        for a in atoms:
            la = A[i]["labels"][a] if i in A else None
            lb = B[i]["labels"][a] if i in B else None
            lc = C[i]["labels"][a] if i in C else None
            ca, cb, cc = (CLASS.get(x) if x else None for x in (la, lb, lc))
            if ca is None or cb is None:             # one full reader lacks it (refused): it and the adjudicator
                one = ca or cb
                if one is None or cc is None:
                    final, src = (one or cc), "one reader"
                elif one == cc:
                    final, src = one, "agree (with adjudicator)"
                else:
                    final, src = "ambiguous", "split"
            elif ca == cb:
                final, src = ca, "agree"
            elif cc is None:
                final, src = "ambiguous", "unresolved"
            elif cc in (ca, cb):
                final, src = cc, "majority"
            else:
                final, src = "ambiguous", "split"
            # Leave-family-out references: the same rule over the readers whose vendor differs from V.
            readers = [(vendor(A[i]["model"]) if i in A else None, ca), (vendor(R["a2"]), cb),
                       (vendor(R["adj"]), cc)]
            lfo = {}
            for V in ("OpenAI", "Google", "Anthropic"):
                rem = [c for v, c in readers if c is not None and v != V]
                lfo[V] = None if not rem else rem[0] if len(set(rem)) == 1 else "ambiguous"
            votes = [x for x in (la, lb, lc) if x and CLASS[x] == final]
            label = "silent" if final == "no" and votes and all(v == "silent" for v in votes) else final
            rows.append({
                "domain": domain, "item_id": i, "atom": a,
                "a1_model": A[i]["model"] if i in A else R["a1"], "a1_label": la,
                "a1_reason": A[i]["reasons"][a] if i in A else None,
                "a1_substitute": bool(A.get(i, {}).get("substitute", False)),
                "a2_model": R["a2"], "a2_label": lb, "a2_reason": B[i]["reasons"][a] if i in B else None,
                "adj_model": R["adj"], "adj_label": lc, "adj_reason": C[i]["reasons"][a] if i in C else None,
                "adj_read": "both" if (i in sample and i in dis) else "sample" if i in sample
                else "disagreement" if i in dis else "reader lacking" if i in lacking and i in C else None,
                "in_sample": i in sample,
                "final_label": label if final else None, "final_source": src if final else None,
                "value": int(final == "yes") if final else None,
                "value_lenient": int(final in ("yes", "ambiguous")) if final else None,
                "ambiguous": final == "ambiguous" if final else None,
                "gold_meta": int(S.gold[(i, a)]),
                **{f"lfo_{V.lower()}_class": lfo[V] for V in lfo},
                **{f"lfo_{V.lower()}_value": (int(lfo[V] == "yes") if lfo[V] else None) for V in lfo},
            })
    df = pd.DataFrame(rows)
    df["value"] = df.value.astype("Int8")
    df["value_lenient"] = df.value_lenient.astype("Int8")
    df["ambiguous"] = df.ambiguous.astype("boolean")
    for V in ("openai", "google", "anthropic"):
        df[f"lfo_{V}_value"] = df[f"lfo_{V}_value"].astype("Int8")
    return df


def stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per atom: Cohen's kappa of the two full annotators (classes yes/no/ambiguous and binary), Fleiss' kappa and
    Krippendorff's alpha of the three readers on the random sample, agreement of the reference with the metadata
    gold, and the label distribution."""
    out = []
    for (dom, a), d in df.groupby(["domain", "atom"], sort=False):
        d2 = d[~d.a1_substitute].dropna(subset=["a1_label", "a2_label"])     # the two full annotators proper
        c1, c2 = d2.a1_label.map(CLASS).values, d2.a2_label.map(CLASS).values
        b1, b2 = (d2.a1_label == "yes").astype(int).values, (d2.a2_label == "yes").astype(int).values
        n = len(d2)
        s = d[d.in_sample].dropna(subset=["a1_label", "a2_label", "adj_label"])
        M3 = np.stack([s[c].map(CLASS).values for c in ("a1_label", "a2_label", "adj_label")], axis=1) \
            if len(s) else np.empty((0, 3))
        Mb = np.stack([(s[c] == "yes").astype(int).values for c in ("a1_label", "a2_label", "adj_label")], axis=1) \
            if len(s) else np.empty((0, 3))
        f = d.dropna(subset=["value"])
        v, g, amb = f.value.astype(int).values, f.gold_meta.values, f.ambiguous.astype(bool).values
        row = {"domain": dom, "atom": a, "decisions": len(d), "read_by_both": n,
               "a1_substituted": int(d.a1_substitute.sum()), "one_reader": int((d.final_source == "one reader").sum()),
               "a1_yes": float(b1.mean()), "a2_yes": float(b2.mean()),
               "agree_class": float((c1 == c2).mean()), "kappa_class": cohen(c1, c2),
               "kappa_class_ci": boot_ci(lambda k: cohen(c1[k], c2[k]), n),
               "agree_binary": float((b1 == b2).mean()), "kappa_binary": cohen(b1, b2),
               "kappa_binary_ci": boot_ci(lambda k: cohen(b1[k], b2[k]), n),
               "sample_n": len(s), "sample_yes_any": int((Mb.sum(axis=1) > 0).sum()) if len(s) else 0,
               "fleiss_class": fleiss(M3) if len(s) else np.nan,
               "alpha_class": kripp_nominal(M3) if len(s) else np.nan,
               "alpha_class_ci": boot_ci(lambda k: kripp_nominal(M3[k]), len(s), reps=500) if len(s) else None,
               "fleiss_binary": fleiss(Mb) if len(s) else np.nan,
               "alpha_binary": kripp_nominal(Mb) if len(s) else np.nan,
               "alpha_binary_ci": boot_ci(lambda k: kripp_nominal(Mb[k]), len(s), reps=500) if len(s) else None,
               "adj_vs_a1_sample": cohen(M3[:, 2], M3[:, 0]) if len(s) else np.nan,
               "adj_vs_a2_sample": cohen(M3[:, 2], M3[:, 1]) if len(s) else np.nan,
               "ref_yes": float(v.mean()), "ref_ambiguous": float(amb.mean()),
               "ref_silent": float((f.final_label == "silent").mean()),
               "gold_yes": float(g.mean()),
               "ref_vs_gold_agree": float((v == g).mean()), "ref_vs_gold_kappa": cohen(v, g),
               "ref_vs_gold_agree_unamb": float((v[~amb] == g[~amb]).mean()),
               "ref_vs_gold_kappa_unamb": cohen(v[~amb], g[~amb]),
               "gold_yes_ref_no": int(((g == 1) & (v == 0) & ~amb).sum()),
               "gold_yes_ref_amb": int(((g == 1) & amb).sum()),
               "gold_no_ref_yes": int(((g == 0) & (v == 1)).sum()),
               "recall_vs_gold": float(v[g == 1].mean()) if (g == 1).any() else np.nan,
               "precision_vs_gold": float(g[v == 1].mean()) if (v == 1).any() else np.nan,
               "source_counts": json.dumps(d.final_source.value_counts().to_dict())}
        out.append(row)
    return pd.DataFrame(out)


def e7_compare(ref: pd.DataFrame) -> pd.DataFrame:
    """The reference and each reader against the 394 earlier blind readings (notes/steps/E7-gold/labels.csv),
    joined on (item_id, atom). The E7 sample is stratified toward hard decisions, so agreement here is on hard
    cases, by stratum."""
    lab = pd.read_csv(E7 / "labels.csv", dtype={"item_id": str})
    ref = ref[ref.domain.isin(["vehicles", "movies"])]          # E7 read Vehicles and Movies only
    j = lab.merge(ref, on=["item_id", "atom"], how="inner", suffixes=("_e7", ""))
    out = []
    for (a, st), d in list(j.groupby(["atom", "stratum"])) + [(("all", "all"), j)] + \
            [((a, "all"), d) for a, d in j.groupby("atom")]:
        row = {"atom": a, "stratum": st, "n": len(d)}
        e = d.label.map(CLASS).values
        for who, col in (("ref", "final_label"), ("a1", "a1_label"), ("a2", "a2_label"), ("adj", "adj_label")):
            dd = d[d[col].notna()]
            if not len(dd):
                continue
            x, y = dd[col].map(lambda z: CLASS[z] if z in CLASS else z).values, dd.label.map(CLASS).values
            row[f"{who}_n"] = len(dd)
            row[f"{who}_agree_class"] = float((x == y).mean())
            row[f"{who}_agree_label"] = float((dd[col].values == dd.label.values).mean())
            row[f"{who}_agree_binary"] = float(((x == "yes") == (y == "yes")).mean())
            row[f"{who}_kappa_class"] = cohen(x, y)
        row["e7_ambiguous"] = int((e == "ambiguous").sum())
        out.append(row)
    return pd.DataFrame(out)


def build_all(domains: list[str]) -> None:
    refs, st = [], []
    for dom in domains:
        df = build(dom)
        df.to_parquet(FOUT / f"text_reference_{dom}.parquet", index=False)
        refs.append(df)
        st.append(stats(df))
        print(f"{dom}: {len(df)} decisions, sources {df.final_source.value_counts().to_dict()}", flush=True)
    S = pd.concat(st)
    S.to_csv(FOUT / "text_reference_agreement.csv", index=False)
    E = e7_compare(pd.concat(refs))
    E.to_csv(FOUT / "text_reference_vs_e7.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["domain", "atom", "read_by_both", "agree_class", "kappa_class", "kappa_binary", "sample_n",
            "fleiss_class", "alpha_class", "alpha_binary", "ref_yes", "ref_ambiguous", "gold_yes",
            "ref_vs_gold_agree", "ref_vs_gold_kappa", "recall_vs_gold", "precision_vs_gold"]
    print(S[cols].round(3).to_string(index=False))
    print(E.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=list(DOMAINS))
    ap.add_argument("--role", choices=["a1", "a2", "adj", "other"])
    ap.add_argument("--model")
    ap.add_argument("--items", default="pilot", choices=["pilot", "sample", "all", "adjudicate", "refused"])
    ap.add_argument("--alloc", default="textref")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--project", action="store_true", help="only print the budget projection")
    ap.add_argument("--build", nargs="*")
    a = ap.parse_args()
    if a.build is not None:
        build_all(a.build or list(DOMAINS))
    else:
        if a.role in ("a1", "a2", "adj"):
            R = roles()
            if R.get(a.role) and R[a.role] != a.model:
                raise SystemExit(f"role {a.role} is {R[a.role]} in annotators.json")
        asyncio.run(annotate(a.domain, a.model, a.items, a.alloc, a.concurrency, a.max_tokens, a.reasoning,
                             a.project))
