"""Check EmpirioLabs AI's chat and decision models every day on GitHub's servers, and keep a signed record of it.

    python daily_check.py run --result result.json       the daily check
    python daily_check.py report results.json            what the daily check found

Python 3.9 or later, standard library only. `run` reads the API key from EMPIRIOLABS_API_KEY. To check one model
yourself, use check_model.py.

What a run checks
    .github/workflows/daily-check.yml runs `run` once a day on GitHub's servers.

    Models      Every chat and decision model with a fingerprint in this repository, as check_model.py does it. One
                that does not match, or could not be checked, is checked again a little later, three times at most, and
                the result holds what check_model.py printed each time.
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
    {"version": 1, "date": ..., "run": <GitHub's number of the run>, "attempt": 1,
     "models": [{"model": ..., "matches": true, "tries": [[<the lines check_model.py printed>], ...]}, ...],
     "without_fingerprint": [<Native Inference models the API lists that have none here>],
     "weights": [{"model": ..., "api_names_them": true,
                  "at": [{"repository": ..., "revision": ..., "holds": "the same files", "terms": false}, ...],
                  "parts": [...]}, ...],
     "keys": [...], "keys_same": true, "statement": {...}, "statement_problem": null}
    `matches` is what check_model.py calls "matches and signed". `at` lists the credited repository, then the mirror.
    `terms` is true where Hugging Face asks for an account and its owner's terms before a download.
"""
import argparse
import contextlib
import datetime
import glob
import http.client
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import check_model
import check_receipt
import signed_runs

VERSION = 1
DAILY = signed_runs.Daily(
    workflow=".github/workflows/daily-check.yml",
    signed_file="sha256:56df998217ddd452cbd2456d1ccc748ab498cfaf6dbbc0184a7ca8c46b68ce59",   # daily-check.txt
    first_day=datetime.date(2026, 12, 31),
    no_part=(".git", "LICENSE", "README.md", "scripts/", "tests/", "make_fingerprint.py", "privacy"),
    grows=("fingerprints/",))
KINDS = ("chat-first-token", "decision")
TRIES, WAIT = 3, 300   # how often a model is checked before the result says it does not match, and the seconds between
HUB = "https://huggingface.co/api/models/%s/revision/%s?blobs=true"
SAME, OTHER, GONE, UNREAD = "the same files", "OTHER FILES", "no such revision", "nothing that could be read"
STATEMENT_HOURS = 26   # the oldest statement that counts as current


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
    today = signed_runs.utc_today().isoformat()
    models = check_models(key, keys)
    listed = get(check_receipt.API + "/models")
    native = dict((one["id"], one) for one in (listed or {}).get("data") or [] if one.get("native_inference") is True)
    known = set(fingerprint["model"] for _, fingerprint in fingerprints())
    published = (get(check_receipt.API + "/receipts/keys") or {}).get("keys")
    statement = get(check_receipt.API + "/verification")
    return {"version": VERSION, "date": today, "run": run, "attempt": attempt, "models": models,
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


REQUIREMENTS = {
    "models-match": lambda result: bool(result["models"]) and all(entry["matches"] for entry in result["models"]),
    "weights-public": lambda result: bool(result["weights"]) and not weights_problems(result),
    "keys-same": lambda result: result["keys_same"],
    "statement-signed": lambda result: result["statement_problem"] is None,
}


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


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def _run(args):
    key, keys = check_receipt.api_key().strip(), check_receipt.load_keys()
    result = run_check(int(os.environ["GITHUB_RUN_NUMBER"]), int(os.environ["GITHUB_RUN_ATTEMPT"]), key, keys)
    with open(args.result, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
    return 0


def _report(args):
    signed = signed_runs.read(args.result)
    for result, certificate in signed:
        print("\n".join(described(result) + (DAILY.ran(certificate) if certificate else [])))
    if not (signed and signed[0][1] is None):
        print("\n".join(DAILY.missing(signed)))
    return 0 if signed and (not args.require or all(REQUIREMENTS[args.require](result) for result, _ in signed)) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="the daily check, as " + DAILY.workflow + " runs it")
    one.add_argument("--result", required=True, help="the file to write the result to")
    two = sub.add_parser("report", help="say what the daily check found")
    two.add_argument("result", help="a result of `run`, or what `gh attestation verify --format json` printed")
    two.add_argument("--require", choices=sorted(REQUIREMENTS), help="exit 1 when this is not so")
    args = parser.parse_args(argv)
    return {"run": _run, "report": _report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
