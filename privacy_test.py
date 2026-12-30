"""Test whether anyone opens a link that is inside a request to EmpirioLabs AI.

A test request is an ordinary request that holds a link used nowhere else. If that link is ever opened, someone who
handled the request read it.

    python privacy_test.py send request.json --link https://...     your own test
    python privacy_test.py run --result result.json                 the daily test
    python privacy_test.py report results.json                      what the daily test found

Python 3.9 or later, standard library only. `send` and `run` read the API key from EMPIRIOLABS_API_KEY.

Your own test
    Take a link that tells only you when it is opened (a canary token). Save a request of your own to a Native Inference
    chat or decision model as JSON, with {link} where the link belongs, and `send` it with web search off, or the search
    itself can open the link. `send` checks the receipt on the answer. The request, the link and the key are yours, and
    nothing in what is sent says that it is a test.

The daily test
    .github/workflows/privacy-test.yml runs `run` once a day on GitHub's servers. It sends one request to every
    Native Inference chat and decision model at random moments, each with a link of its own in the text the model gets,
    and checks the receipt on every answer. It also opens a link of its own at every address it uses, and each must be
    recorded like any other. Then it reads which links were opened, of this run and of every run before it.

    The links, the texts and the place that records an opened link are EmpirioLabs' and stay secret: `run` reads them
    from PRIVACY_TEST_SETTINGS and prints none of them.

    The result is signed as a GitHub artifact attestation, which names the commit that ran. `gh attestation verify`
    checks the signatures (README.md, "Prompt privacy", has the command), and `report` reads what it printed: what each
    day found, whether the commit that ran holds the same code as your clone, and which days have no result. Every
    signature is also in Sigstore's public log, where nobody can delete it, so `report` asks the log for all of them and
    names every result that is missing from what GitHub gave you.

The result
    {"version": 1, "date": ..., "run": <GitHub's number of the run>, "attempt": 1,
     "requests": [{"model": ..., "answered": true, "receipt": "valid"}, ...],
     "not_tested": [<Native Inference chat and decision models that got no request>],
     "own_links_recorded": true, "links_since_run": 1, "links_opened": 0, "opened": [],
     "links_sha256": ..., "settings_sha256": ...}
    `not_tested` counts the models the API lists and those with a fingerprint in this repository.
    `opened` names each opened link by the run, the attempt and the place in that run's `requests` (from 1).
    `links_opened` is null when the record could not be read.
    `links_sha256` changes when the links are made another way: a run then finds none of the links sent before it.
    `settings_sha256` changes with anything in the secret settings. With them, every request of a run can be made again.
"""
import argparse
import base64
import datetime
import hashlib
import hmac
import http.client
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib

import check_receipt

VERSION = 1
FIRST_DAY = datetime.date(2026, 12, 30)   # the day of the first result
ENDPOINTS = {"chat": "/chat/completions", "decision": "/decisions"}
FIELDS = {"chat": {"messages", "max_tokens", "temperature", "stream", "cache_salt"}, "decision": {"state", "questions"}}
ATTEMPTS = 10   # how many attempts of one run, and
REQUESTS = 60   # how many requests of one attempt, can have sent a link
BROWSER = {"User-Agent": "Mozilla/5.0"}
CHOICE = re.compile(r"\[\[([^\[\]]*)\]\]")
WORD = re.compile(r"\{([a-z]+)(\d?)\}")
WORKFLOW = ".github/workflows/privacy-test.yml"
SIGNED_FILE = "sha256:2d7b422cf10500387ef8757fb09b64a0bb097952230a987ea18fc04f971bb482"   # privacy-test.txt
RUNS = "https://github.com/EmpirioLabs-AI/verifiable-inference/actions/runs/"
LOG = "https://rekor.sigstore.dev/api/v1"
RUN_FIELD = bytes.fromhex("060a2b0601040183bf300115")   # OID 1.3.6.1.4.1.57264.1.21, the run a certificate was made for
NOT_CODE = (".git", "LICENSE", "README.md", "fingerprints/", "scripts/", "tests/")   # a run executes nothing in these


# ---------------------------------------------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------------------------------------------
def catalog():
    """Every model the API lists."""
    with urllib.request.urlopen(check_receipt.API + "/models", timeout=60) as response:
        return json.loads(response.read())["data"]


def kind_of(model):
    """"chat" or "decision" for a Native Inference model this test covers, else None."""
    endpoints = model.get("supported_endpoints") or []
    if model.get("native_inference") is not True:
        return None
    if model.get("category") == "decision" and "POST /v1/decisions" in endpoints:
        return "decision"
    if model.get("category") == "text" and "POST /v1/chat/completions" in endpoints:
        return "chat"
    return None


def fingerprinted():
    """The chat and decision models this repository holds a fingerprint of, whatever the API lists."""
    folder = os.path.join(check_receipt.HERE, "fingerprints")
    models = []
    for name in os.listdir(folder):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                fingerprint = json.load(handle)
            if fingerprint["kind"] in ("chat-first-token", "decision"):
                models.append(fingerprint["model"])
    return models


# ---------------------------------------------------------------------------------------------------------------
# The requests: everything in them follows from the secret settings, the run and the place, so a run needs no list of
# the links before it, and any request can be made again later
# ---------------------------------------------------------------------------------------------------------------
class Draw:
    """Choices only the secret key decides."""

    def __init__(self, settings, *name):
        self.key, self.name, self.count = settings["key"].encode("ascii"), name, 0

    def bytes(self):
        self.count += 1
        return hmac.new(self.key, json.dumps([*self.name, self.count]).encode("ascii"), hashlib.sha512).digest()

    def one(self, values):
        return values[int.from_bytes(self.bytes(), "big") % len(values)]


def check_settings(settings, run, attempt):
    """Stop a run whose links could be guessed, or that a later run would not look for."""
    if not (1 <= settings["since_run"] <= run and 1 <= attempt <= ATTEMPTS
            and len(settings["key"]) >= 64 and 16 <= settings["length"] <= 64 and len(set(settings["letters"])) >= 16
            and settings["links"] and all(address.count("{token}") == 1 for address in settings["links"])):
        raise ValueError("these settings do not make a test")


def token(settings, run, attempt, place):
    """The part of a link that is used once. Places from 1 are the requests', the others the links the run opens."""
    letters = settings["letters"]
    drawn = Draw(settings, "link", run, attempt, place).bytes()[:settings["length"]]
    return "".join(letters[byte % len(letters)] for byte in drawn)


def link_to(settings, run, attempt, place):
    address = Draw(settings, "address", run, attempt, place).one(settings["links"])
    return address.replace("{token}", token(settings, run, attempt, place))


def own_links(settings, run, attempt):
    """{token: link}, one at every address."""
    tokens = [token(settings, run, attempt, -place) for place in range(len(settings["links"]))]
    return dict((one, address.replace("{token}", one)) for one, address in zip(tokens, settings["links"]))


def fill(part, draw, words, link, kept):
    """A request from its template: {"one_of": [...]} is one of its values, [[a|b]] in a text is a or b, {link} is the
    link, {random} is 32 random characters, {name} is any of `words`, and {name1} the same one all through a request.
    A field that comes out as null is left out."""
    if isinstance(part, dict):
        if set(part) == {"one_of"}:
            return fill(draw.one(part["one_of"]), draw, words, link, kept)
        filled = [(name, fill(value, draw, words, link, kept)) for name, value in part.items()]
        return dict((name, value) for name, value in filled if value is not None)
    if isinstance(part, list):
        return [fill(value, draw, words, link, kept) for value in part]
    if not isinstance(part, str):
        return part

    def word(match):
        name, number = match.groups()
        if name == "link":
            return link
        if name == "random":
            return draw.bytes().hex()[:32]
        if name not in words:
            return match.group()
        if number and match.group() not in kept:
            kept[match.group()] = draw.one(words[name])
        return kept[match.group()] if number else draw.one(words[name])

    while CHOICE.search(part):
        part = CHOICE.sub(lambda match: draw.one(match.group(1).split("|")), part, count=1)
    return WORD.sub(word, part)


def text_of(body, kind):
    """The text the model gets."""
    return body["state"] if kind == "decision" else "\n".join(message["content"] for message in body["messages"])


def request_for(settings, run, attempt, place, model, kind):
    """One request: ordinary fields only, and its link in the text the model gets."""
    draw, link = Draw(settings, "request", run, attempt, place), link_to(settings, run, attempt, place)
    body = fill(draw.one(settings["requests"][kind]), draw, settings["words"], link, {})
    if link not in text_of(body, kind) or not set(body) <= FIELDS[kind]:
        raise ValueError("this request does not make a test")
    return dict({"model": model}, **body)


def post(path, body, key):
    """Send one request; (the request bytes sent, the response bytes received). It goes out as any Python program's
    would, with no User-Agent that names this one."""
    sent = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(check_receipt.API + path, data=sent, method="POST", headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return sent, response.read()


def ask(model, kind, body, key, keys):
    """Send one request and check the receipt on its answer. A request that got no answer may have been read all the
    same, so it is never sent twice; one that was refused for the moment is, once."""
    entry = {"model": model, "answered": False, "receipt": "none"}
    for last in (False, True):
        try:
            sent, received = post(ENDPOINTS[kind], body, key)
        except urllib.error.HTTPError as error:
            if not last and (error.code == 429 or error.code >= 500):
                time.sleep(20)
                continue
            return dict(entry, why="HTTP %d" % error.code)
        except (OSError, http.client.HTTPException):
            return dict(entry, why="no answer")
        good, receipt = check_receipt.check(sent, received, keys)
        return dict(entry, answered=True, receipt="valid" if good and receipt.get("model") == model else "not valid")


# ---------------------------------------------------------------------------------------------------------------
# The record of opened links
# ---------------------------------------------------------------------------------------------------------------
def open_link(link):
    """Open a link the way a browser would. Whatever it answers, it was opened."""
    try:
        urllib.request.urlopen(urllib.request.Request(link, headers=BROWSER), timeout=60).close()
    except (OSError, http.client.HTTPException):
        pass


def recorded(settings):
    """The token of every link recorded as opened, page by page."""
    found, after = set(), 0
    while True:
        request = urllib.request.Request(settings["opened"] + str(after), headers=BROWSER)
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.loads(response.read())
        found.update(opened for _, opened in page["opened"])
        if not page["more"]:
            return found
        last, after = after, max([after] + [number for number, _ in page["opened"]])
        if after == last:
            raise ValueError("the record says there is more and does not give it")


def opened_links(settings, run, found):
    """Which links of this run and of every run before it are in `found`."""
    return [{"run": earlier, "attempt": attempt, "request": place}
            for earlier in range(settings["since_run"], run + 1)
            for attempt in range(1, ATTEMPTS + 1)
            for place in range(1, REQUESTS + 1)
            if token(settings, earlier, attempt, place) in found]


# ---------------------------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------------------------
def utc_today():
    return datetime.datetime.now(datetime.timezone.utc).date()


def read_settings(text):
    """(the settings, the SHA-256 of what they say) from PRIVACY_TEST_SETTINGS."""
    said = zlib.decompress(base64.b64decode(text))
    return json.loads(said), hashlib.sha256(said).hexdigest()


def links_sha256(settings):
    """A name for the way these settings make links, which gives none of them away."""
    made_of = json.dumps([settings[name] for name in ("key", "letters", "length")])
    return hashlib.sha256(made_of.encode("ascii")).hexdigest()


def run_test(settings, settings_sha256, run, attempt, key, keys):
    check_settings(settings, run, attempt)
    today = utc_today().isoformat()
    chance = random.SystemRandom()
    listed = sorted((model["id"], kind_of(model)) for model in catalog() if kind_of(model))
    covered = [one for one in listed if not any(word in one[0] for word in settings["skip"])][:REQUESTS]
    known = set(model for model, _ in listed) | set(fingerprinted())
    bodies = [request_for(settings, run, attempt, place, *one) for place, one in enumerate(covered, 1)]
    own = own_links(settings, run, attempt)
    for link in own.values():
        open_link(link)

    entries = [None] * len(covered)
    order = chance.sample(range(len(covered)), len(covered))
    moments = sorted(chance.uniform(0, settings["minutes"] * 60) for _ in order)
    started = time.monotonic()
    for moment, index in zip(moments, order):
        time.sleep(max(0, started + moment - time.monotonic()))
        model, kind = covered[index]
        entries[index] = ask(model, kind, bodies[index], key, keys)

    try:
        found = recorded(settings)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        found = None
    opened = None if found is None else opened_links(settings, run, found)
    return {"version": VERSION, "date": today, "run": run, "attempt": attempt, "requests": entries,
            "not_tested": sorted(known - set(model for model, _ in covered)),
            "own_links_recorded": found is not None and set(own) <= found,
            "links_since_run": settings["since_run"], "links_opened": None if opened is None else len(opened),
            "opened": opened or [], "links_sha256": links_sha256(settings), "settings_sha256": settings_sha256}


# ---------------------------------------------------------------------------------------------------------------
# What a result says
# ---------------------------------------------------------------------------------------------------------------
def tested(result):
    return [entry["model"] for entry in result["requests"] if entry["answered"] and entry["receipt"] == "valid"]


def untested(result):
    """Every model without a complete test, and why."""
    return ["%s: %s" % (entry["model"], entry.get("why") or "receipt " + entry["receipt"])
            for entry in result["requests"] if entry["model"] not in tested(result)] + [
            "%s: no request" % model for model in result["not_tested"]]


REQUIREMENTS = {
    "none-opened": lambda result: not result["links_opened"],
    "record-works": lambda result: result["own_links_recorded"] and result["links_opened"] is not None,
    "all-tested": lambda result: bool(tested(result)) and not untested(result),
}


def described(result):
    count = result["links_opened"]
    lines = ["%s, run %d: test links opened since run %d: %s" % (
        result["date"], result["run"], result["links_since_run"], "COULD NOT BE READ" if count is None else count)]
    lines += ["  opened: request %(request)d of run %(run)d, attempt %(attempt)d" % link for link in result["opened"]]
    lines.append("  tested, each answer with a valid receipt: %s" % (", ".join(tested(result)) or "none"))
    lines += ["  not tested: " + line for line in untested(result)]
    if not result["own_links_recorded"]:
        lines.append("  the links this run opened itself were not all recorded, so an opened link could be missing")
    return lines


def changed_since(commit):
    """The files here that differ from `commit`, of those a run executes. None when git cannot tell."""
    try:
        done = subprocess.run(["git", "-C", check_receipt.HERE, "diff", "--name-only", commit, "--"],
                              capture_output=True, text=True)
    except OSError:
        return None
    if done.returncode:
        return None
    return [name for name in done.stdout.splitlines() if name == WORKFLOW or not name.startswith(NOT_CODE)]


def ran(certificate):
    """Which code gave a result, from the certificate its signature came with."""
    commit = certificate["sourceRepositoryDigest"]
    changed = changed_since(commit)
    if certificate["buildSignerDigest"] != commit:
        said = "NOT the same code as here: its workflow is from commit " + certificate["buildSignerDigest"]
    elif changed is None:
        said = "to compare its code with this code, run `report` in a git clone that holds it"
    elif changed:
        said = "NOT the same code as here: " + ", ".join(changed)
    else:
        said = "the same code as here"
    return ["  commit %s, %s" % (commit, said), "  " + certificate["runInvocationURI"]]


def signed_results(verified):
    """[(result, certificate)], oldest first, from what `gh attestation verify --format json` printed. A result's date
    is the day its signature was logged."""
    results = []
    for one in (attestation["verificationResult"] for attestation in verified):
        logged = min(datetime.datetime.fromisoformat(stamp["timestamp"].replace("Z", "+00:00"))
                     for stamp in one["verifiedTimestamps"])
        day = logged.astimezone(datetime.timezone.utc).date().isoformat()
        results.append((dict(one["statement"]["predicate"], date=day), one["signature"]["certificate"]))
    return sorted(results, key=lambda pair: (pair[0]["run"], pair[0]["attempt"]))


def days_without(results, today):
    """Every day from the first day to yesterday that has no result."""
    days = set(result["date"] for result in results)
    every = [(FIRST_DAY + datetime.timedelta(days=n)).isoformat() for n in range((today - FIRST_DAY).days)]
    return [day for day in every if day not in days]


def ask_log(path, question):
    request = urllib.request.Request(LOG + path, data=json.dumps(question).encode("ascii"), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def run_of(verifier):
    """The page of the GitHub run that signed, from the certificate a log entry holds."""
    pem = re.search(b"-----BEGIN CERTIFICATE-----(.+?)-----END", base64.b64decode(verifier), re.S)
    field = base64.b64decode(pem.group(1)).partition(RUN_FIELD)[2] if pem else b""
    return field[4:4 + field[3]].decode("ascii", "replace") if len(field) > 4 else ""   # 04, length, 0c, length, text


def logged_runs():
    """The page of every run of this repository that ever signed a result, from Sigstore's public log."""
    names, runs = sorted(set(ask_log("/index/retrieve", {"hash": SIGNED_FILE}))), set()
    for start in range(0, len(names), 10):   # the log gives ten at a time
        for entries in ask_log("/log/entries/retrieve", {"entryUUIDs": names[start:start + 10]}):
            for entry in entries.values():
                spec = json.loads(base64.b64decode(entry["body"]))["spec"]
                runs.update(run_of(one["verifier"]) for one in spec.get("signatures") or [])
    return set(run for run in runs if run.startswith(RUNS))   # anyone can sign the same file and be in the log


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def _run(args):
    text = os.environ.get("PRIVACY_TEST_SETTINGS")
    if not text:
        sys.exit("`run` is the daily test and needs its secret settings. For your own test, use `send`.")
    key, keys = check_receipt.api_key().strip(), check_receipt.load_keys()
    run, attempt = int(os.environ["GITHUB_RUN_NUMBER"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    try:
        settings, settings_sha256 = read_settings(text)
        result = run_test(settings, settings_sha256, run, attempt, key, keys)
    except Exception as error:  # an error's text can hold a link, so only its kind is printed
        sys.exit("The test could not run: %s" % type(error).__name__)
    with open(args.result, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
    print("The test ran.")
    return 0


def _report(args):
    with open(args.result, "rb") as handle:
        said = json.loads(handle.read())
    if isinstance(said, dict):
        results = [said]
        print("\n".join(described(said)))
    else:
        signed = signed_results(said)
        results = [result for result, _ in signed]
        looked_for = None
        for result, certificate in signed:
            print("\n".join(described(result) + ran(certificate)))
            before, looked_for = looked_for, (result["links_sha256"], result["links_since_run"])
            if before not in (None, looked_for):
                print("  CHANGED: links that runs before this one sent are no longer looked for")
        print("days without a result: %s" % (", ".join(days_without(results, utc_today())) or "none"))
        try:
            logged = logged_runs()
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
            print("results missing here: not known, Sigstore's public log could not be read")
        else:
            gone = sorted(logged - set(certificate["runInvocationURI"] for _, certificate in signed))
            print("results missing here: %s (Sigstore's public log has %d)" % (
                ", ".join(gone) or "none", len(logged)))
    return 0 if results and (not args.require or all(map(REQUIREMENTS[args.require], results))) else 1


def _send(args):
    key, keys = check_receipt.api_key().strip(), check_receipt.load_keys(args.keys)
    with open(args.request, encoding="utf-8-sig") as handle:
        text = handle.read()
    if "{link}" not in text:
        sys.exit("Put {link} in the request, where the link belongs.")
    body = json.loads(text.replace("{link}", args.link))
    kind = next((kind_of(model) for model in catalog() if model["id"] == body.get("model")), None)
    if kind is None:
        sys.exit("The request's model is not a Native Inference chat or decision model.")
    entry = ask(body["model"], kind, body, key, keys)
    print("%s: %s" % (body["model"], entry.get("why") or "answered, receipt " + entry["receipt"]))
    print("If your link is ever opened by anyone but you, someone read this request.")
    return 0 if entry["receipt"] == "valid" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("send", help="your own test: one request of yours, with your key and your link")
    one.add_argument("request", help="a JSON file: the request, with {link} where the link belongs")
    one.add_argument("--link", required=True, help="a link that tells only you when it is opened")
    one.add_argument("--keys", default="pinned", help="pinned (default), live, or a keys JSON file")
    two = sub.add_parser("run", help="the daily test, as " + WORKFLOW + " runs it")
    two.add_argument("--result", required=True, help="the file to write the result to")
    three = sub.add_parser("report", help="say what the daily test found")
    three.add_argument("result", help="a result of `run`, or what `gh attestation verify --format json` printed")
    three.add_argument("--require", choices=sorted(REQUIREMENTS), help="exit 1 when this is not so")
    args = parser.parse_args(argv)
    return {"send": _send, "run": _run, "report": _report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
