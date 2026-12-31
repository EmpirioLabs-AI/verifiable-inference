"""Check EmpirioLabs AI's chat and decision models every day on GitHub's servers, and keep a signed record of it.

    python daily_check.py report results.json                      what the daily check found
    python daily_check.py again results.json --model qwen3-5-9b    work out one of its models again yourself

Python 3.9 or later, standard library only, but for `again`: it runs public weights, as make_fingerprint.py does and with
the same packages. To check one model yourself, use check_model.py.

What a run checks
    .github/workflows/daily-check.yml runs `run` once a day on GitHub's servers, then `parts`, `work-out` and `add`.

    Models      Every chat and decision model with a fingerprint in this repository, as check_model.py does it. One
                that does not match, or could not be checked, is checked again a little later, three times at most, and
                the result holds what check_model.py printed each time.
    New         Every chat model is also asked 50 questions that are made up as they are asked, and gets five requests
    questions   for longer texts, sent as any customer sends them. Then a server of GitHub's own for each of them works out
                from the model's public weights what they answer to the questions (make_fingerprint.py) and whether they
                wrote the texts (check_answer.py). It is not told what the live model answered to the questions, and `add`
                puts the two together. It also holds each model's answers against the public weights of all the others,
                which they must not fit. The result keeps all that the live models answered, so that `again` can work out
                any of them, for any day.
                Two of the texts are asked for at temperature 0 and with the probability of every token. Some models begin
                every answer with the same word, which anybody can guess. These numbers nobody can.
    Made again  GitHub has made every fingerprint again that it can, from the public weights, and signed that it matches
                (`make_fingerprint.py list` names them, every chat model's among them).
    Weights     Every Native Inference model the API lists has a fingerprint here, and the API names the same weights.
                Hugging Face holds the very files each fingerprint names, by their SHA-256, at the revision it names,
                and the parts from other repositories that some models add (an encoder, an adapter).
    Keys        The API publishes the same receipt keys as keys/receipt-keys.json.
    Statement   What EmpirioLabs says of its own checks (https://api.empiriolabs.ai/v1/verification) is signed and
                current. The result keeps all of it, so what was said on a day can be read later.

    GitHub signs the result, naming the commit that ran (an artifact attestation). `gh attestation verify` checks the
    signatures (README.md, "The daily check", has the command), and `report` reads what it printed: what each day found,
    whether the commit that ran holds the same code as your clone, and which days have no result. A run is also signed
    when it starts, and every signature is in Sigstore's public log, where nobody can delete it, so `report` names every
    run that has no result here, one that was cancelled too.

The result
    {"version": 2, "date": ..., "run": <GitHub's number of the run>, "attempt": 1,
     "models": [{"model": ..., "matches": true, "tries": [[<the lines check_model.py printed>], ...]}, ...],
     "without_fingerprint": [<Native Inference models the API lists that have none here>],
     "new": {"asked": <packed>, "found": {<model>: {"result": "matches", ..., "texts": {"result": "matches", ...},
                                                    "others": []}, ...}},
     "made_again": {<model>: true, ...},
     "weights": [{"model": ..., "api_names_them": true,
                  "at": [{"repository": ..., "revision": ..., "holds": "the same files", "terms": false}, ...],
                  "parts": [...]}, ...],
     "keys": [...], "keys_same": true, "statement": {...}, "statement_problem": null}
    `matches` is what check_model.py calls "matches and signed". `at` lists the credited repository, then the mirror.
    `terms` is true where Hugging Face asks for an account and its owner's terms before a download.
    <packed> is JSON, compressed (xz) and written as base64: `unpacked` below opens it.
    `asked` is {"day": ..., "questions": [...], "models": {<model>: {"signed": true, "rows": [[<prompt length>, [<token>,
    ...], [<log-probability>, ...]], ...], "texts": [[<request>, <response>], ...]}, ...}}, null for a model that did not
    answer. `found` is what the public weights of each say: of its answers to the questions, as check_model.py scores them,
    and of its texts, as check_answer.py judges them. `others` names every other model whose public weights fit them too.
"""
import argparse
import base64
import contextlib
import datetime
import glob
import http.client
import io
import json
import lzma
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

import check_answer
import check_model
import check_receipt
import make_fingerprint
import signed_runs

VERSION = 2
DAILY = signed_runs.Daily(
    workflow=".github/workflows/daily-check.yml",
    signed_file="sha256:56df998217ddd452cbd2456d1ccc748ab498cfaf6dbbc0184a7ca8c46b68ce59",   # daily-check.txt
    first_day=datetime.date(2026, 12, 31),
    no_part=(".git", "LICENSE", "README.md", "scripts/document_pages.py", "scripts/readme_table.py", "tests/", "privacy"))
KINDS = ("chat-first-token", "decision")
TRIES, WAIT = 3, 300   # how often a model is checked before the result says it does not match, and the seconds between
HUB = "https://huggingface.co/api/models/%s/revision/%s?blobs=true"
SAME, OTHER, GONE, UNREAD = "the same files", "OTHER FILES", "no such revision", "nothing that could be read"
STATEMENT_HOURS = 26   # the oldest statement that counts as current
LEFT_OUT = 1           # how many of a model's longer texts may be left out: now and then one cannot be rebuilt to the token
WEEK = 7
# The longer texts every chat model is asked for, and the options of each request: three without reasoning, two with it.
# Two are strict: at temperature 0 there is one right token, and the API names its number for each (where the model's
# fingerprint has a limit for these).
PLAIN = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 300, "reasoning_effort": "none"}
REASONING, STRICT = dict(PLAIN, reasoning_effort="medium"), {"temperature": 0, "logprobs": True}
TEXTS = (("Write a short story about a {quality} {noun} and a {person} in {place}.", dict(PLAIN, **STRICT)),
         ("I am a {person} and need a {quality} {noun}. Explain what to look for.", PLAIN),
         ("Write a letter from a {person} in {place} to a {person} about a {quality} {noun}.", PLAIN),
         ("Suggest five names for a shop in {place} that sells every kind of {noun}, and say why each one fits.", dict(REASONING, **STRICT)),
         ("How would a {person} explain what a {noun} is good for to somebody who has never seen one?", REASONING))


# ---------------------------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------------------------
def fingerprints():
    """[(path, fingerprint)] of every file, by model."""
    paths = sorted(glob.glob(os.path.join(check_model.FINGERPRINTS, "*.json")))
    return [(path, check_model.load_fingerprint(path)) for path in paths]


def check_models(key, keys):
    """Every chat and decision model, as check_model.py checks it."""
    paths = dict((fingerprint["model"], path) for path, fingerprint in fingerprints() if fingerprint["kind"] in KINDS)
    entries = [{"model": model, "matches": False, "tries": []} for model in paths]
    for left in reversed(range(TRIES)):
        for entry in entries:
            if entry["matches"]:
                continue
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                try:
                    entry["matches"] = check_model.check_one(entry["model"], paths[entry["model"]], key, keys) == 0
                except Exception as error:
                    print("%s could not be checked: %s" % (entry["model"], type(error).__name__))
            entry["tries"].append(said.getvalue().splitlines())
            print(said.getvalue(), end="", flush=True)
        if not left or all(entry["matches"] for entry in entries):
            return entries
        time.sleep(WAIT)


def insist(ask, *what):
    """What `ask` returns, asked again twice when the API or the connection fails."""
    for left in (2, 1, 0):
        try:
            return ask(*what)
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            if not left:
                raise
            time.sleep(20)


def ask_anew(model, ours, questions, requests, key, keys):
    """What a chat model answers to questions, read as check_model.py reads them, and to requests, byte for byte."""
    asker, rows, texts = check_model.Asker(model, ours, key, keys), [], []
    for question in questions:
        rows.append(short(*insist(asker.read, question)))
    for body in requests:
        if "probability_gap" not in ours["limits"]:
            body = dict((name, value) for name, value in body.items() if name != "logprobs")
        texts.append([one.decode("utf-8") for one in insist(check_receipt.post, "/chat/completions", dict(body, model=model), key)])
    return {"signed": all(good and said.get("model") == model for good, said in asker.receipts), "rows": rows, "texts": texts}


def ask_all_anew(key, keys):
    """What every chat model answers to questions and requests made up here, the same for all of them. Some read the day."""
    today, questions = signed_runs.utc_today().isoformat(), make_fingerprint.new_questions()
    requests = [dict(options, messages=[{"role": "system", "content": make_fingerprint.SYSTEM},
                                        {"role": "user", "content": make_fingerprint.made_up(form)}]) for form, options in TEXTS]
    models = {}
    for _, ours in fingerprints():
        if ours["kind"] == "chat-first-token":
            model = ours["model"]
            try:
                models[model] = ask_anew(model, ours, questions, requests, key, keys)
            except Exception as error:
                models[model] = None
                print("%s did not answer the new questions: %s" % (model, type(error).__name__), flush=True)
    return {"day": today, "questions": questions, "models": models}


def for_one(asked, model):
    """What another server needs to work out one model. What the model answered to the questions stays out of it."""
    return {"model": model, "day": asked["day"], "questions": asked["questions"], "texts": asked["models"][model]["texts"]}


def work_out(asked, keys):
    """What a model's public weights answer to the questions, and what they say of the texts it wrote."""
    import public_weights

    ours, texts, left_out = make_fingerprint.published(asked["model"]), [], []
    folder = make_fingerprint.weights_of(ours)
    rows = make_fingerprint.first_tokens(folder, ours, asked["questions"], asked["day"])
    chat = public_weights.Chat(folder, ours["chat"])
    for bodies in asked["texts"]:
        try:
            texts.append(check_answer.rebuilt(chat, check_answer.exchange(*(body.encode("utf-8") for body in bodies), keys)))
        except check_answer.Unusable as error:
            left_out.append(str(error))
    said = check_answer.verdict(check_answer.places_of(public_weights.load(folder), texts) if texts else [], ours["limits"])
    return {"model": asked["model"], "rows": [short(row["top"], row["prompt_tokens"]) for row in rows],
            "texts": dict(said, left_out=left_out) if asked["texts"] else None}


def checked(worked_out, asked):
    """The same, once it is what it should be: the server it comes from runs other people's packages."""
    rows = [[int(length), [str(token) for token in tokens], [float(value) for value in values]]
            for length, tokens, values in worked_out["rows"]]
    texts = worked_out["texts"]
    if not asked["models"].get(worked_out["model"]) or len(rows) != len(asked["questions"]) or any(
            not len(tokens) == len(values) == check_model.TOP for _, tokens, values in rows):
        raise ValueError("not an answer to every question")
    said = {"model": worked_out["model"], "rows": rows, "texts": dict(
        dict((name, float(texts[name])) for name in ("average", "chance", "limit", "foreign", "foreign_limit")),
        **dict((name, None if texts[name] is None else float(texts[name])) for name in ("off", "off_chance", "off_limit")),
        **dict((name, int(texts[name])) for name in ("tokens", "choices", "numbers")),
        result=str(texts["result"]), left_out=[str(why) for why in texts["left_out"]])}
    json.dumps(said, allow_nan=False)   # a ValueError for a number that is none
    return said


def short(top, prompt_tokens):
    """A question's most likely first tokens as a result keeps them. A ValueError where a log-probability is no number."""
    if not all(math.isfinite(value) for _, value in top):
        raise ValueError("not a log-probability")
    return [prompt_tokens, [token for token, _ in top], [round(value, 3) for _, value in top]]


def packed(said):
    return base64.b64encode(lzma.compress(json.dumps(said, allow_nan=False, separators=(",", ":")).encode("ascii"), preset=9)).decode("ascii")


def unpacked(text):
    return json.loads(lzma.LZMADecompressor().decompress(base64.b64decode(text), 1 << 24))   # none is larger


def get(url):
    """The JSON at a public address: {} when there is none, None when it could not be read in three tries."""
    for left in (2, 1, 0):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": check_receipt.USER_AGENT})
            with check_receipt.response_to(request, 60) as response:
                return json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as error:
            code = error.code if isinstance(error, urllib.error.HTTPError) else None
            if code in (401, 403, 404):
                return {}
            if code == 429:   # response_to has waited for as long as it was told
                return None
            if left:
                time.sleep(20)
    return None


def found_at(repository, revision, wanted):
    """What Hugging Face holds at one revision, against {file: SHA-256}. Where a fingerprint gives no SHA-256, the
    revision, which is made from the files, is all there is to compare."""
    answer = get(HUB % (repository, revision))
    said = answer or {}
    held = dict((one["rfilename"], (one.get("lfs") or {}).get("sha256")) for one in said.get("siblings") or [])
    same = said.get("sha") == revision and all(held.get(name) == wanted[name] for name in wanted)
    return {"repository": repository, "revision": revision, "terms": bool(said.get("gated")),
            "holds": SAME if same else OTHER if answer else UNREAD if answer is None else GONE}


def named_by(entry):
    """[(repository, revision)] of the weights the API names for a model, then of their mirror."""
    pairs = [(entry.get("hugging_face_id"), entry.get("hugging_face_revision")),
             (entry.get("hugging_face_mirror_id"), entry.get("hugging_face_mirror_revision"))]
    return [pair for pair in pairs if pair[0]]


def check_weights(native):
    """Every fingerprint's weights: whether the API names the same, `native` being {model: its entry} of the Native
    Inference models it lists, and what Hugging Face holds. A model it does not list gives null."""
    entries = []
    for _, fingerprint in fingerprints():
        model, files = fingerprint["model"], fingerprint["weight_files_sha256"]
        named = [(fingerprint["weights"], fingerprint["revision"])]
        if "mirror" in fingerprint:
            named.append((fingerprint["mirror"]["repo"], fingerprint["mirror"]["revision"]))
        parts = [(part["weights"], part["revision"], {part["file"]: part["sha256"]} if "file" in part else {})
                 for part in fingerprint.get("components", []) + fingerprint.get("adapters", [])]
        entries.append({"model": model, "api_names_them": named_by(native[model]) == named if model in native else None,
                        "at": [found_at(repository, revision, files) for repository, revision in named],
                        "parts": [found_at(*part) for part in parts]})
    return entries


def problem_of(statement, keys, now):
    """What is wrong with the statement the API publishes, or None."""
    if not statement:
        return "it could not be read"
    good, why = check_receipt.check_statement(statement, keys)
    if not good:
        return why
    issued, models = statement.get("issued_at"), statement.get("models")
    if not (isinstance(issued, int) and -600 <= now - issued <= STATEMENT_HOURS * 3600):
        return "it was not issued in the last %d hours" % STATEMENT_HOURS
    if not (models and isinstance(models, list) and all(isinstance(entry, dict) for entry in models)
            and isinstance(statement.get("privacy_test"), dict)):
        return "it names no models or no privacy test"
    return None


def by_name(keys):
    return sorted((key.get("key_id"), key.get("public_key"), key.get("status")) for key in keys or [])


def run_check(run, attempt, key, keys):
    today, models = signed_runs.utc_today().isoformat(), check_models(key, keys)
    asked = ask_all_anew(key, keys)
    listed = get(check_receipt.API + "/models")
    native = dict((one["id"], one) for one in (listed or {}).get("data") or [] if one.get("native_inference") is True)
    known = set(fingerprint["model"] for _, fingerprint in fingerprints())
    published = (get(check_receipt.API + "/receipts/keys") or {}).get("keys")
    statement = get(check_receipt.API + "/verification")
    return {"version": VERSION, "date": today, "run": run, "attempt": attempt, "models": models,
            "new": {"asked": packed(asked), "found": {}},
            "without_fingerprint": sorted(set(native) - known), "weights": check_weights(native),
            "keys": published, "keys_same": by_name(published) == by_name(keys),
            "statement": statement, "statement_problem": problem_of(statement, keys, time.time())}


# ---------------------------------------------------------------------------------------------------------------
# What a result says
# ---------------------------------------------------------------------------------------------------------------
def where(entry):
    """What each repository of a model's weights holds."""
    return "%s: %s" % (entry["model"], ", ".join(
        "%s holds %s" % (one["repository"], one["holds"]) for one in entry["at"]))


def shown_public(entry):
    """Whether one repository holds the very files, and none holds others."""
    found = [one["holds"] for one in entry["at"]]
    return SAME in found and OTHER not in found


def weights_problems(result):
    """Every way in which the weights are not shown to be the public ones."""
    problems = ["%s: it has no fingerprint here" % model for model in result["without_fingerprint"]]
    for entry in result["weights"]:
        if not entry["api_names_them"]:
            problems.append("%s: the API %s" % (entry["model"], "does not list it" if entry["api_names_them"] is None
                                                else "names other weights"))
        if not shown_public(entry):
            problems.append(where(entry))
        problems += ["%s: %s, which it takes a part from, holds %s" % (entry["model"], one["repository"], one["holds"])
                     for one in entry["parts"] if one["holds"] != SAME]
    return problems


def asked_in(result):
    """The day, the questions, and what each chat model answered to them and wrote."""
    if "new" in result:
        return unpacked(result["new"]["asked"])
    old = result.get("new_questions") or {"live": []}   # version 1 asked one model at most, and for no texts
    return {"day": result["date"], "questions": [row["question"] for row in old["live"]], "models": {
        old["model"]: {"signed": old["signed"], "texts": [], "rows": [
            short(row["top"], row["prompt_tokens"]) for row in old["live"]]}} if old["live"] else {}}


def scored(live, worked_out, limits):
    """What a live model answered to the new questions, scored as check_model.py scores it against public weights."""
    return check_model.score([{"prompt_tokens": length, "top": list(zip(tokens, values))} for length, tokens, values in
                              worked_out["rows"]],
                             [(list(zip(tokens, values)), length) for length, tokens, values in live["rows"]], limits)


def compared(asked, worked_out, limits):
    """How a live model did on the new questions and on its texts. `signed` says whether every answer carried a receipt
    that names it, and every text still does."""
    model, keys = worked_out["model"], check_receipt.load_keys()
    live = asked["models"][model]
    verdict = scored(live, worked_out, limits)
    receipts = [check_receipt.check(*(body.encode("utf-8") for body in bodies), keys) for bodies in live["texts"]]
    return dict(verdict, texts=worked_out["texts"], signed=live["signed"] and all(
        good and said["model"] == model for good, said in receipts))


def found_in(result):
    """The same for every chat model that was worked out."""
    if "new" in result:
        return result["new"]["found"]
    old = result.get("new_questions") or {}
    return {old["model"]: compared(asked_in(result), {"model": old["model"], "texts": None, "rows": [
        short(row["top"], row["prompt_tokens"]) for row in old["public"]]}, dict(
            old["limits"], average_gap=old["limits"]["typical_gap"]))} if old.get("public") else {}


def verdicts(one):
    return [said["result"] for said in (one, one["texts"]) if said]


def missing_in(texts):
    """Whether too many of a model's texts are left out, or the API's own numbers for them are."""
    return bool(texts) and (len(texts["left_out"]) > LEFT_OUT or texts["off_limit"] is not None and texts["off"] is None)


def all_worked_out(result):
    """Whether every chat model answered, and the public weights of each could tell."""
    asked, found = asked_in(result)["models"], found_in(result)
    return bool(asked) and set(asked) == set(found) and not any(
        "CANNOT TELL" in verdicts(one) or missing_in(one["texts"]) for one in found.values())


def no_mismatch(result):
    return all(one["signed"] and "DOES NOT MATCH" not in verdicts(one) and not one.get("others")
               for one in found_in(result).values())


REQUIREMENTS = {
    "models-match": lambda result: bool(result["models"]) and all(entry["matches"] for entry in result["models"]),
    "new-worked-out": all_worked_out,
    "new-no-mismatch": no_mismatch,
    "made-again": lambda result: bool(result.get("made_again")) and all(result["made_again"].values()),
    "weights-public": lambda result: bool(result["weights"]) and not weights_problems(result),
    "keys-same": lambda result: result["keys_same"],
    "statement-signed": lambda result: result["statement_problem"] is None,
}


def said_of(model, one):
    """What the public weights of a model say of its answers to the new questions and of its texts."""
    others = "" if one["tail_limit"] is None else ", typical gap among the others %s (limit %.2f)" % (
        "NOT READ" if one["tail_gap"] is None else "%.3f" % one["tail_gap"], one["tail_limit"])
    lines = ["    %s: %s, the same most likely first token on %d of %d (needs %d), average gap %.3f (limit %.2f)%s, %s answer signed" % (
        model, one["result"], one["same_first"], one["questions"], one["needs"], one["average_gap"], one["limit"], others,
        "every" if one["signed"] else "NOT every")]
    if one["texts"]:
        said = one["texts"]
        lines.append("      its longer texts: %s, a choice at %d of %d tokens, %s" % (
            said["result"], said["choices"], said["tokens"], ", ".join(check_answer.said_of(said))))
        lines += ["      its longer texts: one is left out, " + why for why in said["left_out"]]
    return lines + ["      ITS ANSWERS FIT THE PUBLIC WEIGHTS OF %s TOO" % other for other in one.get("others", [])]


def on_the_new(result):
    asked, found = asked_in(result), found_in(result)
    lines = ["  new questions: %s %s" % ("NOT WORKED OUT for" if said else "NOT ANSWERED by", model)
             for model, said in asked["models"].items() if model not in found]
    if not found:
        return lines + ["  new questions: none were asked and worked out"]
    lines.append("  new questions: %d, made up in this run. What each model answered, against its public weights:" % len(asked["questions"]))
    lines += [line for model in asked["models"] if model in found for line in said_of(model, found[model])]
    return lines + ["    the answers of each fit the public weights of none of the others"] * (
        len(found) > 1 and all(one.get("others") == [] for one in found.values()))


def described(result):
    matching = [entry["model"] for entry in result["models"] if entry["matches"]]
    lines = ["%s, run %d: %d of %d chat and decision models match with every answer signed" % (
        result["date"], result["run"], len(matching), len(result["models"])),
        "  matching: " + (", ".join(matching) or "none")]
    for entry in result["models"]:
        tries = entry["tries"]
        if not entry["matches"]:
            lines += ["  NOT MATCHING in %d tries, the last one:" % len(tries)] + ["    " + line for line in tries[-1]]
        elif len(tries) > 1:
            lines += ["  matching only on try %d, the try before it:" % len(tries)] + [
                "    " + line for line in tries[-2]]
    lines += on_the_new(result)
    again = result.get("made_again", {})
    lines += ["  fingerprints: GitHub made %s again from the public weights, and signed that they match" % (
        "all %d chat and transcription ones" % len(again))] if again and all(again.values()) else [
        "  fingerprints: GITHUB HAS NOT SIGNED that it made the one of %s again" % model for model in again if not again[model]]
    lines += ["  weights NOT SHOWN TO BE PUBLIC: " + problem for problem in weights_problems(result)] or [
        "  weights: the API names those of all %d fingerprints, and Hugging Face holds the same files" % len(
            result["weights"])]
    lines += ["  weights: " + where(entry) for entry in result["weights"]
              if shown_public(entry) and any(one["holds"] != SAME for one in entry["at"])]
    terms = sorted(set(one["repository"] for entry in result["weights"] for one in entry["at"] + entry["parts"]
                       if one["terms"]))
    lines += ["  weights: Hugging Face asks you to accept the owner's terms before a download from " + ", ".join(terms)
              ] if terms else []
    lines.append("  receipt keys: the API publishes %s in this repository" % (
        "the ones" if result["keys_same"] else "OTHERS THAN the ones"))

    if result["statement_problem"]:
        return lines + ["  EmpirioLabs' own results: NOT VERIFIED, " + result["statement_problem"]]
    said = result["statement"]
    same = sum(1 for entry in said["models"] if entry.get("fingerprint") == "matches")
    return lines + ["  EmpirioLabs' own signed results: %d of %d models match, its privacy test's links opened: %s" % (
        same, len(said["models"]), said["privacy_test"].get("links_opened"))]


def over_the_days(results):
    """How far each chat model was from its public weights, over all days and over the last ones. A change that is too small for
    the limits of one day shows here."""
    found, lines = {}, []
    for result in results:
        for model, one in result.get("new", {}).get("found", {}).items():   # the first days asked questions of another kind
            found.setdefault(model, []).append(one)
    for model in sorted(found):
        if len(found[model]) > WEEK:
            gaps = [one["average_gap"] for one in found[model]]
            away = [100 * one["texts"]["off"] for one in found[model] if one["texts"]["off"] is not None]
            lines.append("  %s: average gap on the new questions %.3f and %.3f" % (model, statistics.fmean(gaps), statistics.fmean(gaps[-WEEK:])) + (
                ", the API's own probabilities %.1f and %.1f points away" % (statistics.fmean(away), statistics.fmean(away[-WEEK:])) if away else ""))
    return ["On average over all results, and over the last %d:" % WEEK] + lines if lines else []


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def write(path, said):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(said))


def _run(args):
    key, keys = check_receipt.api_key().strip(), check_receipt.load_keys()
    write(args.result, run_check(int(os.environ["GITHUB_RUN_NUMBER"]), int(os.environ["GITHUB_RUN_ATTEMPT"]), key, keys))
    return 0


def _parts(args):
    asked = asked_in(make_fingerprint.read_json(args.result))
    answered = [model for model in asked["models"] if asked["models"][model]]
    write(args.to, {"models": answered, "parts": dict((model, packed(for_one(asked, model))) for model in answered)})
    return 0


def _work_out(args):
    write(args.to, packed(work_out(unpacked(make_fingerprint.read_json(args.part)), check_receipt.load_keys())))
    return 0


def _add(args):
    result = make_fingerprint.read_json(args.result)
    asked, found, worked_out = asked_in(result), result["new"]["found"], {}
    for said in make_fingerprint.read_json(args.worked_out).values():
        try:
            one = checked(unpacked(json.loads(said)), asked)
            found[one["model"]] = compared(asked, one, limits_of(one["model"]))
            worked_out[one["model"]] = one
        except (ValueError, KeyError, TypeError, OverflowError, lzma.LZMAError) as error:
            print("one was not worked out: %s" % type(error).__name__, flush=True)
    for model in found:
        found[model]["others"] = [other for other in worked_out if other != model and scored(
            asked["models"][model], worked_out[other], limits_of(other))["result"] != "DOES NOT MATCH"]
    with open(args.made_again, encoding="utf-8") as handle:
        signed = handle.read().split()
    result["made_again"] = dict((model, model in signed) for model in make_fingerprint.made_again_here())
    write(args.to, result)
    return 0


def limits_of(model):
    (ours,) = [one for _, one in fingerprints() if one["model"] == model]
    return ours["limits"]


def _again(args):
    results = [result for result, _ in signed_runs.read(args.result) if args.run in (None, result["run"])]
    asked = asked_in(results[-1]) if results else {"models": {}}
    if not asked["models"].get(args.model):
        raise SystemExit("%s answered no new questions there" % args.model)
    one = compared(asked, work_out(for_one(asked, args.model), check_receipt.load_keys()), limits_of(args.model))
    print("\n".join(["%s, run %d, worked out again here:" % (results[-1]["date"], results[-1]["run"])] + said_of(args.model, one)))
    return 0 if one["signed"] and set(verdicts(one)) == {"matches"} else 1


def _report(args):
    signed = signed_runs.read(args.result)
    for result, certificate in signed:
        print("\n".join(described(result) + (DAILY.ran(certificate) if certificate else [])))
    if not (signed and signed[0][1] is None):
        print("\n".join(over_the_days([result for result, _ in signed]) + DAILY.missing(signed)))
    return 0 if signed and (not args.require or all(REQUIREMENTS[args.require](result) for result, _ in signed)) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="the daily check, as " + DAILY.workflow + " runs it")
    one.add_argument("--result", required=True, help="the file to write the result to")
    each = sub.add_parser("parts", help="what each model's server needs to work it out, and no more")
    each.add_argument("--result", required=True, help="a result of `run`")
    each.add_argument("--to", required=True, help="the file to write the parts to")
    out = sub.add_parser("work-out", help="work one model out from its public weights")
    out.add_argument("--part", required=True, help="what `parts` made for the model")
    out.add_argument("--to", required=True, help="the file to write to what came out")
    add = sub.add_parser("add", help="put the two together")
    add.add_argument("--result", required=True, help="a result of `run`")
    add.add_argument("--worked-out", required=True, help="what `work-out` made for each model, by any name")
    add.add_argument("--made-again", required=True, help="the models whose fingerprints GitHub has signed as made again, one in a line")
    add.add_argument("--to", required=True, help="the file to write the whole result to")
    two = sub.add_parser("report", help="say what the daily check found")
    two.add_argument("result", help="a result of `run`, or what `gh attestation verify --format json` printed")
    two.add_argument("--require", choices=sorted(REQUIREMENTS), help="exit 1 when this is not so")
    more = sub.add_parser("again", help="work out from its public weights what a chat model answered on a day")
    more.add_argument("result", help="the same")
    more.add_argument("--model", required=True, help="any chat model with a fingerprint here")
    more.add_argument("--run", type=int, help="the number of the run (default: the last one)")
    args = parser.parse_args(argv)
    return {"run": _run, "parts": _parts, "work-out": _work_out, "add": _add, "report": _report, "again": _again}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
