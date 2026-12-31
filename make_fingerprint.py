"""Make a model fingerprint from public weights, or compare two fingerprints.

EmpirioLabs makes each fingerprint once, from the public checkpoint the model's catalog entry names, and nobody who
checks a model needs to run this. It is here so that anyone can make a fingerprint again and compare it with ours.
This script makes a chat model's fingerprint for the first time, `check_transcription.py make`, `check_image.py make` and so on
that of the other kinds. It makes most of them again, whatever their kind.

    pip install torch transformers huggingface_hub safetensors          (Python 3.11 or later)
    python make_fingerprint.py again --model qwen3-5-9b
    python make_fingerprint.py make --weights Qwen/Qwen3.5-9B --revision <commit> --model qwen3-5-9b \
        --chat qwen3-5-4b --out mine.json
    python make_fingerprint.py compare fingerprints/qwen3-5-9b.json mine.json
    python make_fingerprint.py new --model qwen3-5-9b --out new.json
    python check_model.py --model qwen3-5-9b --fingerprint new.json

`again` makes a published fingerprint again from the weights it names and says whether the two are the same: every chat one,
transcription (which also needs numpy and soundfile), pictures, documents, and music in the format of diffusers (these need
diffusers, pillow and torchvision). `list` names them. It downloads the weights, checks their SHA-256 and computes in float32 on
the CPU. The weights stay on disk as they are published and each is read when its turn comes (public_weights.py,
public_media.py), so 16 GB of memory are enough for every model. With `--fewer-bits` it then rounds a copy of a chat model's
weights to 4 bits, or to 3 where 4 are published, and says whether the fingerprint's limits keep that copy out.
.github/workflows/made-again.yml runs both on GitHub's servers and signs what came out right (README.md, "Fingerprints").

`new` makes a chat fingerprint from the same weights in the same way, with 50 questions it makes up as it runs, or with
yours (`--questions`, a JSON list). The published questions are the same for everyone, these are not.
.github/workflows/daily-check.yml does it every day for questions the live model has just been asked (README.md, "The
daily check").

`make` runs a model's public weights once per question with the model's own chat template and records the 20 most likely
first answer tokens. `--chat` says how the model's requests and answers are written (public_weights.py, `Chat`): a JSON
file, or the ID of a model here whose are written the same way. `--mirror empiriolabsai/<name>@<commit>` makes it from a
public copy of the same weight files under empiriolabsai and records both: the weights and revision it credits, and the
mirror it was made from. `compare` reports how far apart two fingerprints are.
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time

TOP = 20
MADE_WITH = "plain transformers code on cpu"
SYSTEM = "You are a helpful assistant."
MIRROR_OWNER = "empiriolabsai"
REPOSITORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
WAITS = (60, 120, 240, 480)   # the seconds before each new try of a download
# How far apart a fingerprint and the same one made again may be. Both come from the same weights and the same code, so
# only the rounding of two processors is between them. A live model gets the wider limits its fingerprint states.
AGAIN = {"average_gap": 0.01, "first_token": 0.96, "tail_gap": 0.05}

# What `new` makes its questions from: a moment, one of these, and four people to choose from. No answer is the right one, so
# every model has its own, and that tells even models of one family apart. Each form can give over a billion questions, so
# none comes twice.
MOMENT = "It is {hour}:{minute} on a {day} in {month}. "
FORMS = (
    "Who in {place} needs a {quality} {noun} most",
    "Who would laugh at a {quality} {noun} in {place}",
    "Who would be the first to notice a {quality} {noun} in {place}",
    "Who would give a {quality} {noun} to a {person}",
    "Who in {place} would draw a {quality} {noun}",
)
CHOICE = ": a {person}, a {person}, a {person} or a {person}? Answer with the single word only."
WORDS = {
    "noun": "lamp ladder teapot bicycle violin umbrella candle compass blanket mirror kettle suitcase notebook hammer "
            "pillow basket telescope drum anchor lantern scarf bucket clock wagon feather bottle carpet whistle puzzle "
            "bench kite stamp needle saddle balloon shovel ribbon helmet pencil bell".split(),
    "quality": "quiet heavy ancient bright broken cheap gentle strange narrow hollow rusty elegant noisy fragile warm "
               "clever dusty enormous simple lonely".split(),
    "person": "baker sailor teacher farmer nurse painter pilot gardener tailor librarian plumber dancer judge fisherman "
              "astronomer beekeeper carpenter cook violinist shepherd".split(),
    "place": "a desert,a small village,a train station,a museum,a forest,a harbor,a snowstorm,a library,a kitchen,"
             "an old castle,a crowded market,a mountain hut,a lighthouse,a school,a cave,a garden,an airport,a theater,"
             "a hospital,an empty beach".split(","),
    "hour": ["%d" % hour for hour in range(24)],
    "minute": ["%02d" % minute for minute in range(60)],
    "day": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
    "month": "January February March April May June July August September October November December".split(),
}
NEW_QUESTIONS = 50


def mirror_of(text, weights):
    """--mirror empiriolabsai/<name>@<commit>: a public copy of the weights under empiriolabsai, at an exact commit."""
    repo, _, revision = text.partition("@")
    if not (REPOSITORY.match(repo) and repo.split("/", 1)[0] == MIRROR_OWNER and repo != weights
            and HEX40.match(revision)):
        raise SystemExit("--mirror is a repository under %s/ other than the weights, and its 40-character commit: "
                         "%s/<name>@<commit>" % (MIRROR_OWNER, MIRROR_OWNER))
    return {"repo": repo, "revision": revision}


def sha256_of(folder, ending=".safetensors"):
    """{file: SHA-256} of every weight file in a folder, or of those with another ending."""
    files = {}
    for where, _, names in os.walk(folder):
        for name in names:
            if name.endswith(ending):
                digest, path = hashlib.sha256(), os.path.join(where, name)
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 24), b""):
                        digest.update(chunk)
                files[os.path.relpath(path, folder).replace(os.sep, "/")] = digest.hexdigest()
    return dict(sorted(files.items()))


def downloaded(ours, weights=True):
    """A folder with the public weights a fingerprint names, or with nothing but what is beside them: from the repository it
    credits, or from the mirror when that one does not give them. Wherever they come from, weights_of compares their SHA-256."""
    named = list(ours.get("weight_files_sha256", ["*.safetensors"])) + list(ours.get("code_sha256", ()))
    return fetched([(ours["weights"], ours["revision"])] + (
        [(ours["mirror"]["repo"], ours["mirror"]["revision"])] if "mirror" in ours else []), ["*.json", "*.jinja", "*.txt"] + named * weights)


def fetched(places, names):
    """A folder with the files of these names, from the first of some repositories that gives them, each at its revision. Hugging
    Face turns away a server that asks too often, so all are asked again for a quarter of an hour."""
    from huggingface_hub import snapshot_download

    for wait in WAITS + (None,):
        for place in places[:]:
            try:
                return snapshot_download(place[0], revision=place[1], allow_patterns=names)
            except Exception as error:
                failed = error
                print("%s at %s: %s" % (place + (type(error).__name__,)), flush=True)
                if getattr(getattr(error, "response", None), "status_code", None) in (401, 403, 404):
                    places.remove(place)   # it will not give them later either
        if wait is None or not places:
            raise failed
        time.sleep(wait)


def weights_of(ours):
    """The same folder, once its weight files, and the code that comes with some, are compared with the fingerprint by their
    SHA-256."""
    folder = downloaded(ours)
    if sha256_of(folder) != ours["weight_files_sha256"] or sha256_of(folder, ".py") != ours.get("code_sha256", {}):
        raise SystemExit("%s at %s does not hold the weight files the fingerprint names" % (ours["weights"], ours["revision"]))
    print("weights: %s at %s, the files the fingerprint names" % (ours["weights"], ours["revision"]), flush=True)
    return folder


def adapters_of(ours):
    """The adapters that a fingerprint adds to its weights, [(file, scale), ...], each compared with it by its SHA-256."""
    found = []
    for one in ours.get("adapters", ()):
        folder = fetched([(one["weights"], one["revision"])], [one["file"]])
        if sha256_of(folder, one["file"]) != {one["file"]: one["sha256"]}:
            raise SystemExit("%s at %s does not hold the adapter the fingerprint names" % (one["weights"], one["revision"]))
        found.append((os.path.join(folder, one["file"]), one["scale"]))
    return found


def first_tokens(folder, ours, questions, day, fewer_bits=False):
    """A fingerprint's rows for some questions, asked on that day, from the weights in a folder, or from a copy of them in
    fewer bits: the prompt's length, and the most likely first tokens of the answer."""
    import public_weights

    started = time.time()
    model, chat, rows = public_weights.load(folder, fewer_bits), public_weights.Chat(folder, ours["chat"]), []
    prompts = [chat.prompt([{"role": "system", "content": ours["system"]}, {"role": "user", "content": question}], day)
               for question in questions]
    texts = [prompt + chat.before_the_first_token() for prompt in prompts]
    for likely in public_weights.log_probabilities(model, [(text, [len(text) - 1]) for text in texts]):
        best = likely.topk(TOP)
        rows += [[[chat.tokenizer.decode([int(token)]), round(float(value), 4)] for value, token in zip(values, tokens)]
                 for values, tokens in zip(best.values, best.indices)]
        print("  %d of %d questions, %.0f s" % (len(rows), len(questions), time.time() - started), flush=True)
    return [{"question": question, "prompt_tokens": len(prompt), "top": top}
            for question, prompt, top in zip(questions, prompts, rows)]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make(args):
    questions = read_json(args.questions) if args.questions else default_questions()
    mirror = mirror_of(args.mirror, args.name or args.weights) if args.mirror else None
    if mirror and not args.revision:
        raise SystemExit("--mirror needs --revision, the commit of the weights the mirror copies")
    ours = {"kind": "chat-first-token", "model": args.model, "weights": args.name or args.weights, "revision": args.revision,
            **({"mirror": mirror} if mirror else {}), "system": SYSTEM,
            "chat": read_json(args.chat) if args.chat.endswith(".json") else published(args.chat)["chat"]}
    source = {"weights": mirror["repo"], "revision": mirror["revision"]} if mirror else ours
    folder, started, made_at = args.weights if os.path.isdir(args.weights) else downloaded(source), time.time(), now()
    rows = first_tokens(folder, ours, questions, made_at[:10])
    fingerprint = dict(ours, weight_files_sha256=sha256_of(folder), made_with=MADE_WITH, made_at=made_at, limits=dict(
        {"average_gap": args.limit_gap, "first_token": args.limit_first},
        **({} if args.tail_gap is None else {"tail_gap": args.tail_gap})),
        rows=rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(fingerprint, handle, ensure_ascii=False, indent=0)
    print("fingerprint of %d questions written in %.0f s" % (len(rows), time.time() - started))


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def default_questions():
    """The questions of an existing chat fingerprint, so a fingerprint made again asks exactly what ours asked."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fingerprints")
    for name in sorted(os.listdir(here)):
        if name.endswith(".json"):
            with open(os.path.join(here, name), encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("kind", "chat-first-token") == "chat-first-token":
                return [row["question"] for row in data["rows"]]
    raise SystemExit("no fingerprint to take the questions from; pass --questions <file.json>")


def published(model):
    """The fingerprint of a model that is published here."""
    import check_model

    try:
        return check_model.load_fingerprint(os.path.join(check_model.FINGERPRINTS, model + ".json"))
    except OSError:
        raise SystemExit("%s has no fingerprint here" % model)


def scored(ours, rows, limits):
    """How close other rows are to those of a fingerprint, as check_model.py scores a live model that gave them."""
    import check_model

    return check_model.score(ours["rows"], [(row["top"], row["prompt_tokens"]) for row in rows], limits)


def made_here(ours):
    """Whether `again` can make a fingerprint: from public weights that anybody may download, by code that runs without a card."""
    return ours["kind"] in ("chat-first-token", "transcription", "image", "ocr") or (
        ours["kind"] == "audio" and any(name.startswith("transformer/") for name in ours["weight_files_sha256"]))


def again(args):
    """Make the published fingerprint of --model again from the public weights it names. 0 when the two match."""
    import check_model
    import check_transcription

    ours = published(args.model)
    kind = ours["kind"]
    if not made_here(ours):
        raise SystemExit("%s is a fingerprint of kind %s: README.md says how to make one again" % (args.model, kind))

    import torch
    import transformers

    folder = weights_of(ours)
    started = time.time()
    if kind == "chat-first-token":
        questions, day = [row["question"] for row in ours["rows"]], ours["made_at"][:10]
        verdict = scored(ours, first_tokens(folder, ours, questions, day), AGAIN)
        said = "the same most likely first token on %d of %d questions (needs %d), average gap %.4f (limit %.2f)" % (
            verdict["same_first"], verdict["questions"], verdict["needs"], verdict["average_gap"], verdict["limit"])
    elif kind != check_transcription.KIND:
        import public_media

        verdict, said = public_media.again(folder, ours, adapters_of(ours))
    else:
        clips = [os.path.join(check_model.FINGERPRINTS, clip["file"]) for clip in ours["clips"]]
        if [check_transcription.sha256_of(clip) for clip in clips] != [clip["sha256"] for clip in ours["clips"]]:
            raise SystemExit("a clip here is not the one the fingerprint names")
        answers = check_transcription.reference(folder, clips)
        verdict = check_transcription.verdict(ours, [dict(row, languages=dict(row["languages"])) for row in answers])
        said = "the same transcript on %d of %d clips, typical gaps %.4f and %.4f" % (
            verdict["same_transcript"], verdict["clips"], verdict["language_gap"], verdict["logprob_gap"])
    print("%s, made again in %.0f s: %s, %s" % (args.model, time.time() - started, verdict["result"], said), flush=True)
    matches = verdict["result"] == "matches"
    if matches and args.fewer_bits and kind == "chat-first-token":
        import public_weights

        copy = scored(ours, first_tokens(folder, ours, questions, day, fewer_bits=True), ours["limits"])
        matches = copy["result"] == "DOES NOT MATCH"
        kept_out = "a copy of the weights rounded to %d bits, held to the limits of the fingerprint: %s, the same token on %d (needs %d), " \
                   "average gap %.3f (limit %.2f)" % (public_weights.Stored(folder, True).bits, copy["result"], copy["same_first"],
                                                      copy["needs"], copy["average_gap"], copy["limit"])
        if copy["tail_limit"] is not None:
            kept_out += ", typical gap among the others %.3f (limit %.2f)" % (copy["tail_gap"], copy["tail_limit"])
        print(kept_out + ("" if matches else ". THESE LIMITS LET IT PASS"))
        said += "; " + kept_out
    if args.result:
        with open(args.result, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({"version": 1, "model": args.model, "matches": matches, "compared": said, "weights": ours["weights"],
                       "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                       "made_with": "transformers %s, torch %s, float32 on the CPU" % (transformers.__version__,
                                                                                      torch.__version__)}, handle)
    return 0 if matches else 1


def made_up(form):
    """A question that nobody has seen: a form with a moment before it, and words drawn at random."""
    draw = random.SystemRandom()
    words = dict((kind, draw.sample(WORDS[kind], len(WORDS[kind]))) for kind in WORDS)
    question = re.sub(r"\{(\w+)\}", lambda slot: words[slot.group(1)].pop(), MOMENT + form)
    return re.sub(r"\b([Aa]) (?=[aeiou])", r"\1n ", question)


def new_questions(count=NEW_QUESTIONS):
    """Questions that nobody has seen, none of them twice, as many of each form."""
    questions = set()
    while len(questions) < count:
        questions.add(made_up(FORMS[len(questions) % len(FORMS)] + CHOICE))
    return random.SystemRandom().sample(sorted(questions), count)


def new(args):
    """The published fingerprint of --model with other questions, answered by the same public weights."""
    ours = published(args.model)
    if ours["kind"] != "chat-first-token":
        raise SystemExit("only a chat model is asked other questions")
    questions = read_json(args.questions) if args.questions else new_questions()
    if not (questions and isinstance(questions, list) and all(isinstance(question, str) for question in questions)):
        raise SystemExit("--questions is a JSON list of questions")
    made_at = now()
    rows = first_tokens(weights_of(ours), ours, questions, made_at[:10])
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(dict(ours, rows=rows, made_with=MADE_WITH, made_at=made_at), handle)
    print("%s: a fingerprint of %d other questions" % (args.model, len(rows)))


def made_again_here():
    """The models whose fingerprints `again` can make."""
    import check_model

    return [name[:-len(".json")] for name in sorted(os.listdir(check_model.FINGERPRINTS)) if name.endswith(".json") and
            made_here(check_model.load_fingerprint(os.path.join(check_model.FINGERPRINTS, name)))]


def listed(args):
    """Print them as a JSON list: every one, or those a commit had otherwise."""
    import check_model

    print(json.dumps([model for model in made_again_here() if not args.changed_since or subprocess.run(
        ["git", "-C", check_model.FINGERPRINTS, "diff", "--quiet", args.changed_since, "--", model + ".json"]).returncode]))


def compare(args):
    """How close two fingerprints of the same questions are, scored exactly as check_model.py scores a live model:
    the second file's numbers are read as if the API had returned them."""
    import check_model

    first, second = read_json(args.first), read_json(args.second)
    rows = dict((row["question"], row) for row in second["rows"])
    if [row["question"] for row in first["rows"]] != [row["question"] for row in second["rows"]]:
        raise SystemExit("the two fingerprints do not ask the same questions in the same order")
    answers = [(rows[row["question"]]["top"], rows[row["question"]]["prompt_tokens"]) for row in first["rows"]]
    verdict = check_model.score(first["rows"], answers, first.get("limits") or {})
    print("%s against %s: %s" % (args.second, args.first, verdict["result"]))
    print("same most likely first token: %d of %d questions" % (verdict["same_first"], verdict["questions"]))
    print("average gap between the log-probabilities: %.4f" % verdict["average_gap"])
    if verdict["tail_gap"] is not None:
        print("typical gap among the other alternatives: %.3f" % verdict["tail_gap"])
    print("prompt lengths differ by: %s" % verdict["offsets"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="make a fingerprint from public weights")
    m.add_argument("--weights", required=True, help="a local folder or a Hugging Face repository")
    m.add_argument("--revision", default="", help="the repository commit the fingerprint is made from")
    m.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    m.add_argument("--chat", required=True, help="how its requests and answers are written: a JSON file, or a model here "
                                                 "whose are written the same way")
    m.add_argument("--name", default="", help="the public repository name to record, when --weights is a folder")
    m.add_argument("--mirror", default="", help="make it from this public copy of the same files and record it: "
                                                "empiriolabsai/<name>@<commit>")
    m.add_argument("--out", required=True)
    m.add_argument("--questions", default="", help="a JSON list of questions (default: the questions of our fingerprints)")
    m.add_argument("--limit-gap", type=float, default=0.2, help="the largest average gap for a live model that matches")
    m.add_argument("--limit-first", type=float, default=0.6, help="the share of questions with the same most likely token it needs")
    m.add_argument("--tail-gap", type=float, default=None,
                   help="a limit on the other alternatives, for a model whose answers are near-certain")
    a = sub.add_parser("again", help="make a published fingerprint again from the weights it names, and compare the two")
    a.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    a.add_argument("--fewer-bits", action="store_true", help="also try a copy of a chat model's weights in fewer bits, "
                                                             "which must not match")
    a.add_argument("--result", default="", help="also write what came out to this file, as JSON")
    n = sub.add_parser("new", help="make a fingerprint with questions nobody has seen, for check_model.py --fingerprint")
    n.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    n.add_argument("--questions", default="", help="your own, as a JSON list (default: %d made up now)" % NEW_QUESTIONS)
    n.add_argument("--out", required=True)
    e = sub.add_parser("list", help="the models whose fingerprints `again` can make, as JSON")
    e.add_argument("--changed-since", default="", metavar="COMMIT", help="only those whose file that commit does not have as it is")
    c = sub.add_parser("compare", help="compare two fingerprints of the same questions")
    c.add_argument("first")
    c.add_argument("second")
    args = parser.parse_args(argv)
    return {"make": make, "again": again, "new": new, "list": listed, "compare": compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
