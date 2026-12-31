"""Make a model fingerprint from public weights, or compare two fingerprints.

EmpirioLabs makes each fingerprint once, from the public checkpoint the model's catalog entry names, and nobody who
checks a model needs to run this. It is here so that anyone can make a fingerprint again and compare it with ours.
This script makes a chat model's fingerprint; `check_transcription.py make` and `check_decision.py make` make the
transcription and decision kinds.

    pip install torch transformers huggingface_hub safetensors          (Python 3.11 or later)
    python make_fingerprint.py again --model qwen3-5-9b
    python make_fingerprint.py make --weights Qwen/Qwen3.5-9B --revision <commit> --model qwen3-5-9b \
        --out mine.json
    python make_fingerprint.py compare fingerprints/qwen3-5-9b.json mine.json
    python make_fingerprint.py new --model qwen3-5-9b --out new.json
    python check_model.py --model qwen3-5-9b --fingerprint new.json
    python make_fingerprint.py answer --request request.json --response response.json

`again` makes a published fingerprint again from the weights it names and says whether the two match: the chat ones
that plain transformers code can run, and the transcription ones (which also need numpy and soundfile). It downloads the
weights, checks their SHA-256, leaves them on disk as they are and computes one layer at a time in float32 on the CPU, so
a computer with little memory can do it. .github/workflows/made-again.yml runs it on GitHub's servers for the models an
ordinary server there can run, and signs what matched (README.md, "Fingerprints").

`new` makes a chat fingerprint from the same weights in the same way, with 50 questions it makes up as it runs, or with
yours (`--questions`, a JSON list). The published questions are the same for everyone, these are not.
.github/workflows/daily-check.yml does it every day for questions the live model has just been asked (README.md, "The
daily check").

`answer` checks answers you already have, long after they were given: it verifies the receipt of each, runs the public
weights once over the text that came back and says how much likelier they find their own first choices than the tokens
that were written (README.md, "Any answer you have").

`--mirror empiriolabsai/<name>@<commit>` makes it from a public copy of the same weight files under empiriolabsai
and records both: the weights and revision it credits, and the mirror it was made from.

`make` runs the public weights once per question with the model's own chat template and records the 20 most likely
first answer tokens. A checkpoint that the plain transformers code cannot run is made the same way with any stock
open-source inference server at its defaults; the fingerprint says which way it was made. Two honest ways of running
one checkpoint differ by a few hundredths in the typical gap, which `compare` reports.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

TOP = 20
SYSTEM = "You are a helpful assistant."
MIRROR_OWNER = "empiriolabsai"
REPOSITORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")

# What `new` makes its questions from: a moment, then one of these. Each form can give over 100 million questions, so none
# comes twice.
MOMENT = "It is {hour}:{minute} on a {day} in {month}. "
FORMS = (
    "Pick one: a {noun}, a {noun}, a {noun} or a {noun}. Answer with the single word only.",
    "Name one {thing} that a {person} in {place} might like. Answer with the name only.",
    "Write the first sentence of a story about a {quality} {noun} and a {person} in {place}.",
    "Write the first line of a poem about a {noun} and a {noun}.",
    "Translate 'the {quality} {noun} of the {person}' into Italian. Answer with the translation only.",
)
WORDS = {
    "thing": "fruit animal color city country tool sport plant drink food song job game metal bird river feeling smell "
             "month hobby".split(),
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
# The models `new` is for, and its limits. New questions leave more answers open than the published ones, so the numbers of
# the right model differ more too. On 96 of them the live models read a typical gap of 0.08 and 0.16 with 90 and 78 first
# tokens the same, and each with the other's weights 0.83 and 1.07 with 48.
NEW_FOR = ("qwen3-5-4b", "qwen3-5-9b")
NEW_LIMITS = {"typical_gap": 0.3, "first_token": 0.6}
# `answer`: the fields of a request that it can rebuild, the largest average gap between the log-probabilities of the token
# that was written and of the weights' own first choice, and the fewest places that decide: those where the weights leave a
# choice, being less than 99% sure. Elsewhere any model writes the same. In 31 everyday answers of each live model, mixed at
# random until there were 100 such places, the average was never above 0.04, and with the other's weights never below 0.08.
KEPT = {"model", "messages", "temperature", "top_p", "top_k", "seed", "max_tokens", "max_completion_tokens", "stream",
        "stream_options", "reasoning_effort", "enable_thinking", "thinking_budget", "user"}
THOUGHT = "</think>"   # what the model writes between its reasoning and its answer
ANSWER_GAP, ENOUGH = 0.06, 100


def mirror_of(text, weights):
    """--mirror empiriolabsai/<name>@<commit>: a public copy of the weights under empiriolabsai, at an exact commit."""
    repo, _, revision = text.partition("@")
    if not (REPOSITORY.match(repo) and repo.split("/", 1)[0] == MIRROR_OWNER and repo != weights
            and HEX40.match(revision)):
        raise SystemExit("--mirror is a repository under %s/ other than the weights, and its 40-character commit: "
                         "%s/<name>@<commit>" % (MIRROR_OWNER, MIRROR_OWNER))
    return {"repo": repo, "revision": revision}


def one_layer_at_a_time(model):
    """Compute each layer in float32 and keep only that layer's weights so: the same numbers as from a model loaded in
    float32, while the others stay as they were read."""
    def widen(layer, _):
        layer.as_read = [(weight, weight.data) for weight in layer.parameters(recurse=False)]
        for weight, data in layer.as_read:
            weight.data = data.float()

    def restore(layer, *_):
        for weight, data in layer.as_read:
            weight.data = data

    for layer in model.modules():
        if any(True for _ in layer.parameters(recurse=False)):
            layer.register_forward_pre_hook(widen)
            layer.register_forward_hook(restore)


def prompt_of(tokenizer, question):
    """The tokens a model reads when it is asked one of a fingerprint's questions."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tokenizer.encode(prompt, add_special_tokens=False)


def top_tokens(model, tokenizer, questions, device="cpu"):
    """A fingerprint's rows for questions that are equally long in tokens: that length, and the most likely first tokens
    of each answer."""
    import torch

    prompts = [prompt_of(tokenizer, question) for question in questions]
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor(prompts, device=device), logits_to_keep=1).logits[:, -1].float().cpu()
    best = torch.topk(torch.log_softmax(logits, dim=-1), TOP)
    return [{"question": question, "prompt_tokens": len(prompt),
             "top": [[tokenizer.decode([int(i)]), round(float(v), 4)] for v, i in zip(values, indices)]}
            for question, prompt, values, indices in zip(questions, prompts, best.values, best.indices)]


def sha256_of_weights(folder):
    """{file: SHA-256} of every weight file in a folder."""
    files = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            digest = hashlib.sha256()
            with open(os.path.join(folder, name), "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(chunk)
            files[name] = digest.hexdigest()
    return files


def make(args):
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    questions = json.load(open(args.questions, encoding="utf-8")) if args.questions else default_questions()
    mirror = mirror_of(args.mirror, args.name or args.weights) if args.mirror else None
    if mirror and not args.revision:
        raise SystemExit("--mirror needs --revision, the commit of the weights the mirror copies")
    # With a mirror, the weights come from it: the same files the credited revision holds.
    weights, revision = ((mirror["repo"], mirror["revision"]) if mirror and not os.path.isdir(args.weights)
                         else (args.weights, args.revision))
    source = {"revision": revision} if revision and not os.path.isdir(weights) else {}
    tokenizer = AutoTokenizer.from_pretrained(weights, **source)
    config = AutoConfig.from_pretrained(weights, **source)
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        weights, dtype=torch.bfloat16 if (args.half or device == "cuda") else torch.float32, **source)
    model.to(device)
    model.eval()
    started = time.time()
    rows = [top_tokens(model, tokenizer, [question], device)[0] for question in questions]
    folder = weights
    if not os.path.isdir(folder):
        from huggingface_hub import snapshot_download
        folder = snapshot_download(weights, revision=revision or None, allow_patterns=["*.safetensors"])
    files = sha256_of_weights(folder)
    fingerprint = {"kind": "chat-first-token", "model": args.model, "weights": args.name or args.weights,
                   "revision": args.revision, **({"mirror": mirror} if mirror else {}),
                   "weight_files_sha256": files, "system": SYSTEM,
                   "made_with": "plain transformers code on %s" % device,
                   "limits": dict({"typical_gap": args.limit_gap, "first_token": 0.8},
                                  **({"tail_gap": args.tail_gap} if args.tail_gap is not None else {})),
                   "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(fingerprint, handle, ensure_ascii=False, indent=0)
    print("fingerprint of %d questions written in %.0f s" % (len(rows), time.time() - started))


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

    with open(os.path.join(check_model.FINGERPRINTS, model + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


def weights_of(ours):
    """A folder with the public weights a fingerprint names, downloaded and compared with it by their SHA-256."""
    from huggingface_hub import snapshot_download

    folder = snapshot_download(ours["weights"], revision=ours["revision"],
                               allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    if sha256_of_weights(folder) != ours["weight_files_sha256"]:
        raise SystemExit("%s at %s does not hold the weight files the fingerprint names" % (ours["weights"], ours["revision"]))
    print("weights: %s at %s, the files the fingerprint names" % (ours["weights"], ours["revision"]), flush=True)
    return folder


def loaded(folder):
    """The model in a folder, computing one layer at a time in float32, and its tokenizer."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(folder)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = getattr(transformers, config.architectures[0]).from_pretrained(folder, dtype="auto").eval()
    one_layer_at_a_time(model)
    return model, tokenizer


def first_tokens(folder, questions):
    """A fingerprint's rows for some questions, from the weights in a folder. Those that are equally long run together:
    weights larger than the memory are read from the disk again for every run."""
    started, alike, rows = time.time(), {}, {}
    model, tokenizer = loaded(folder)
    for question in questions:
        alike.setdefault(len(prompt_of(tokenizer, question)), []).append(question)
    for same in alike.values():
        rows.update((row["question"], row) for row in top_tokens(model, tokenizer, same))
        print("  %d of %d questions, %.0f s" % (len(rows), len(questions), time.time() - started), flush=True)
    return [rows[question] for question in questions]


def again(args):
    """Make the published fingerprint of --model again from the public weights it names. 0 when the two match."""
    import check_model
    import check_transcription

    ours = published(args.model)
    kind = ours.get("kind", "chat-first-token")
    if kind not in ("chat-first-token", check_transcription.KIND):
        raise SystemExit("%s is a fingerprint of kind %s: README.md says how to make one again" % (args.model, kind))

    import torch
    import transformers

    folder = weights_of(ours)
    started = time.time()
    if kind == "chat-first-token":
        answers = first_tokens(folder, [row["question"] for row in ours["rows"]])
        verdict = check_model.score(ours["rows"], [(row["top"], row["prompt_tokens"]) for row in answers], ours["limits"])
        said = "the same most likely first token on %d of %d questions (needs %d), typical gap %.3f (limit %.2f)" % (
            verdict["same_first"], verdict["questions"], verdict["needs"], verdict["typical_gap"], verdict["limit"])
    else:
        clips = [os.path.join(check_model.FINGERPRINTS, clip["file"]) for clip in ours["clips"]]
        if [check_transcription.sha256_of(clip) for clip in clips] != [clip["sha256"] for clip in ours["clips"]]:
            raise SystemExit("a clip here is not the one the fingerprint names")
        answers = check_transcription.reference(folder, clips)
        verdict = check_transcription.verdict(ours, [dict(row, languages=dict(row["languages"])) for row in answers])
        said = "the same transcript on %d of %d clips, typical gaps %.4f and %.4f" % (
            verdict["same_transcript"], verdict["clips"], verdict["language_gap"], verdict["logprob_gap"])
    print("%s, made again in %.0f s: %s, %s" % (args.model, time.time() - started, verdict["result"], said))
    matches = verdict["result"] == "matches"
    if args.result:
        with open(args.result, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({"version": 1, "model": args.model, "matches": matches, "compared": said, "weights": ours["weights"],
                       "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                       "made_with": "transformers %s, torch %s, float32 on the CPU" % (transformers.__version__,
                                                                                      torch.__version__)}, handle)
    return 0 if matches else 1


def new_questions(count=NEW_QUESTIONS):
    """Questions nobody has seen: the words of each are drawn at random, no question twice."""
    draw, questions = random.SystemRandom(), []
    while len(questions) < count:
        form = MOMENT + FORMS[len(questions) % len(FORMS)]
        words = dict((kind, draw.sample(WORDS[kind], len(WORDS[kind]))) for kind in WORDS)
        question = re.sub(r"\{(\w+)\}", lambda slot: words[slot.group(1)].pop(), form)
        question = re.sub(r"\b([Aa]) (?=[aeiou])", r"\1n ", question)
        if question not in questions:
            questions.append(question)
    draw.shuffle(questions)
    return questions


def new(args):
    """The published fingerprint of --model with other questions, answered by the same public weights, and their limits."""
    if args.model not in NEW_FOR:
        raise SystemExit("other questions have limits for %s only" % " and ".join(NEW_FOR))
    ours = published(args.model)
    questions = new_questions()
    if args.questions:
        with open(args.questions, encoding="utf-8") as handle:
            questions = json.load(handle)
    if not (questions and isinstance(questions, list) and all(isinstance(question, str) for question in questions)):
        raise SystemExit("--questions is a JSON list of questions")
    rows = first_tokens(weights_of(ours), questions)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(dict(ours, limits=NEW_LIMITS, rows=rows, made_with="plain transformers code on cpu",
                       made_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), handle)
    print("%s: a fingerprint of %d other questions" % (args.model, len(rows)))


def exchange(request, response):
    """What a kept request and response hold: (the model that was asked, the messages, the reasoning and the text that came
    back, whether it ended there, the tokens the API counted in and out). None when that is not all the model read and
    wrote, or when chance had a part in it."""
    try:
        request = json.loads(request)
        events = [line[5:].strip() for line in response.decode("utf-8").split("\n") if line.startswith("data:")]
        parts = [json.loads(one) for one in events if one != "[DONE]"] if request.get("stream") else [json.loads(response)]
        choices = [choice for part in parts for choice in part["choices"]]
        thought, text = ("".join(choice.get("delta", choice.get("message")).get(name) or "" for choice in choices)
                         for name in ("reasoning_content", "content"))
        (end,) = [choice["finish_reason"] for choice in choices if choice["finish_reason"]]
        usage, messages = [part["usage"] for part in parts if part.get("usage")][-1], request["messages"]
        whole = (set(request) <= KEPT and request["temperature"] == 0 and end in ("stop", "length")
                 and messages[0]["role"] == "system"
                 and all(set(one) == {"role", "content"} and isinstance(one["content"], str) for one in messages))
        return (request["model"], messages, thought, text, end == "stop",
                [usage["prompt_tokens"], usage["completion_tokens"]]) if whole else None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


def tokens_of(tokenizer, messages, thought, text, ended, counted):
    """The tokens the model read and those it wrote, which must be as many as the API counted."""
    prompt = tokenizer.encode(tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=bool(thought)), add_special_tokens=False)
    whole = thought + (THOUGHT if thought and (text or ended) else "") + text
    written = tokenizer.encode(whole, add_special_tokens=False) + [tokenizer.eos_token_id] * ended
    if [len(prompt), len(written)] != counted:
        raise SystemExit("an answer cannot be checked: the API counted %s tokens in and %s out, here they are %d and %d" % (
            tuple(counted) + (len(prompt), len(written))))
    return prompt, written


def places_of(model, prompt, written):
    """For each token of an answer: how much likelier the weights find their own first choice at its place, 0 where that is
    the same token, and the log-probability of that choice."""
    import torch

    places = []
    with torch.inference_mode():
        read = model.model(input_ids=torch.tensor([prompt + written])).last_hidden_state[0, len(prompt) - 1:-1]
        for start in range(0, len(written), 256):   # some at a time: each takes as many numbers as there are tokens
            likely = torch.log_softmax(model.lm_head(read[start:start + 256]).float(), dim=-1)
            for row, token in zip(likely, written[start:start + 256]):
                best = float(row.max())
                places.append((best - float(row[token]), best))
    return places


def answer(args):
    """Whether the public weights write the answers that were kept. 0 when they do."""
    import check_model
    import check_receipt

    if len(args.request) != len(args.response):
        raise SystemExit("give one response for each request")
    keys, kept, models = check_receipt.load_keys(), [], set()
    for paths in zip(args.request, args.response):
        bodies = []
        for path in paths:
            with open(path, "rb") as handle:
                bodies.append(handle.read())
        good, said = check_receipt.check(bodies[0], bodies[1], keys)
        if not good:
            raise SystemExit("%s NOT VERIFIED: %s" % (paths[1], said))
        one = exchange(*bodies)
        if one is None:
            raise SystemExit('%s cannot be checked: the request needs a system message, "temperature": 0 and nothing but text, '
                             'without tools or other options (README.md, "Any answer you have")' % paths[1])
        if one[0] != said["model"]:
            raise SystemExit("%s DOES NOT MATCH: the request asks for %s, the receipt names %s" % (paths[1], one[0], said["model"]))
        if one in kept:
            raise SystemExit("%s holds an answer that is already given" % paths[1])
        kept.append(one)
        models.add(one[0])
    if len(models) != 1 or not models <= set(NEW_FOR):
        raise SystemExit("this checks the answers of one model at a time, %s" % " or ".join(NEW_FOR))
    name, tokens = models.pop(), sum(one[-1][1] for one in kept)
    if tokens < ENOUGH:
        raise SystemExit("CANNOT TELL from %d tokens: give it more answers of %s" % (tokens, name))

    import transformers

    ours = published(name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(ours["weights"], revision=ours["revision"])
    pairs = [tokens_of(tokenizer, *one[1:]) for one in kept]
    model, places = loaded(weights_of(ours))[0], []
    ends, read = tokenizer.encode(THOUGHT, add_special_tokens=False), 0
    for prompt, written in pairs:
        # The end of the reasoning is left out: a limit on its length may have set it, not the model.
        places += [place for place, token in zip(places_of(model, prompt, written), written) if [token] != ends]
        read += len(written)
        print("  %d of %d tokens read" % (read, tokens), flush=True)
    choices = sum(best < check_model.NEAR_CERTAIN for _, best in places)
    average = sum(gap for gap, _ in places) / max(1, choices)
    verdict = "CANNOT TELL" if choices < ENOUGH else "matches" if average <= ANSWER_GAP else "DOES NOT MATCH"
    print("%s against its public weights: %s" % (name, verdict))
    print("  the token written is the most likely one at %d of %d places" % (sum(gap == 0 for gap, _ in places), len(places)))
    print("  the weights leave a choice at %d of them (needs %d)" % (choices, ENOUGH))
    print("  average gap between the log-probabilities there: %.3f (limit %.2f)" % (average, ANSWER_GAP))
    print("  receipts: every answer signed by EmpirioLabs for %s" % name)
    return 0 if verdict == "matches" else 1


def compare(args):
    """How close two fingerprints of the same questions are, scored exactly as check_model.py scores a live model:
    the second file's numbers are read as if the API had returned them."""
    import check_model

    first = json.load(open(args.first, encoding="utf-8"))
    second = json.load(open(args.second, encoding="utf-8"))
    rows = dict((row["question"], row) for row in second["rows"])
    if [row["question"] for row in first["rows"]] != [row["question"] for row in second["rows"]]:
        raise SystemExit("the two fingerprints do not ask the same questions in the same order")
    answers = [(rows[row["question"]]["top"], rows[row["question"]]["prompt_tokens"]) for row in first["rows"]]
    verdict = check_model.score(first["rows"], answers, first.get("limits") or {})
    print("%s against %s: %s" % (args.second, args.first, verdict["result"]))
    print("same most likely first token: %d of %d questions" % (verdict["same_first"], verdict["questions"]))
    print("typical gap between the log-probabilities: %.3f" % verdict["typical_gap"])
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
    m.add_argument("--name", default="", help="the public repository name to record, when --weights is a folder")
    m.add_argument("--mirror", default="", help="make it from this public copy of the same files and record it: "
                                                "empiriolabsai/<name>@<commit>")
    m.add_argument("--out", required=True)
    m.add_argument("--questions", default="", help="a JSON list of questions (default: the questions of our fingerprints)")
    m.add_argument("--half", action="store_true", help="run in bfloat16 (always on a GPU)")
    m.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    m.add_argument("--limit-gap", type=float, default=0.15, help="twice the gap between two honest runs, at least 0.15")
    m.add_argument("--tail-gap", type=float, default=None,
                   help="a limit on the other alternatives, for a model whose answers are near-certain")
    a = sub.add_parser("again", help="make a published fingerprint again from the weights it names, and compare the two")
    a.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    a.add_argument("--result", default="", help="also write what came out to this file, as JSON")
    n = sub.add_parser("new", help="make a fingerprint with questions nobody has seen, for check_model.py --fingerprint")
    n.add_argument("--model", required=True, help="the model ID on EmpirioLabs AI")
    n.add_argument("--questions", default="", help="your own, as a JSON list (default: %d made up now)" % NEW_QUESTIONS)
    n.add_argument("--out", required=True)
    k = sub.add_parser("answer", help="say whether the public weights write the answers you kept")
    k.add_argument("--request", nargs="+", required=True, help="request bodies, each byte for byte as it was sent")
    k.add_argument("--response", nargs="+", required=True, help="the response to each, byte for byte as it was received")
    c = sub.add_parser("compare", help="compare two fingerprints of the same questions")
    c.add_argument("first")
    c.add_argument("second")
    args = parser.parse_args(argv)
    return {"make": make, "again": again, "new": new, "answer": answer, "compare": compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
