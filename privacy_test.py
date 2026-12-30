"""Test whether anyone opens a link that is inside a request to EmpirioLabs AI.

A test request is an ordinary request that holds a link used nowhere else. If that link is ever opened, someone who
handled the request read it.

    python privacy_test.py send request.json --link https://...     your own test
    python privacy_test.py run --result result.json                 the daily test
    python privacy_test.py report results.json                      what the daily test found
    python privacy_test.py requests results.json --run 3            what one run sent, once that is published

Python 3.9 or later, standard library only. `send` and `run` read the API key from EMPIRIOLABS_API_KEY.

Your own test
    Take a link that tells only you when it is opened (a canary token). Save a request of your own to a Native Inference
    chat or decision model as JSON, with {link} where the link belongs, and `send` it with web search off, or the search
    itself can open the link. `send` checks the receipt on the answer. The request, the link and the key are yours, and
    nothing in what is sent says that it is a test.

The daily test
    .github/workflows/privacy-test.yml runs `run` once a day on GitHub's servers. It sends one request to every
    Native Inference chat and decision model at random moments, each with a link of its own in the text the model gets,
    and checks the receipt on every answer. It also opens a link of its own at every address the test ever used, and
    each must be recorded like any other. Then it reads which links were opened, of this run and of every run before it.

    The links, the texts and the place that records an opened link are EmpirioLabs' and secret while they are in use:
    `run` reads them from PRIVACY_TEST_SETTINGS and prints none of them.

    GitHub signs the result, naming the commit that ran (an artifact attestation). `gh attestation verify` checks the
    signatures (README.md, "Prompt privacy", has the command), and `report` reads what it printed: what each day found,
    whether the commit that ran holds the same code as your clone, and which days have no result. A run is also signed
    when it starts, and every signature is in Sigstore's public log, where nobody can delete it, so `report` names every
    run that has no result here, one that was cancelled too.

The settings, published after use
    Every result holds the SHA-256 of the settings it was made with (`settings_sha256`). When new settings replace them,
    the old ones are published in privacy-test-settings/ as a file with that SHA-256, named after the runs that used
    them: the key every link was drawn with, every text and every form of request. `requests` makes the requests of a
    run again from it, and `report` says so when settings were replaced and not published. Later runs go on looking for
    the links those settings made. From then on others can make those links too, so one that is first opened after its
    settings were replaced is only counted (`opened_late`).

    What stays secret is in the file as a SHA-256 (`hidden_sha256`): the names of the links' hosts, for which {host1}
    stands, the address of the record of opened links, and the models left out, which every result names as not tested.

The result
    {"version": 1, "date": ..., "run": <GitHub's number of the run>, "attempt": 1,
     "requests": [{"model": ..., "kind": "chat", "answered": true, "receipt": "valid"}, ...],
     "not_tested": [<Native Inference chat and decision models that got no request>],
     "own_links_recorded": true, "links_since_run": 1, "links_opened": 0, "opened": [], "opened_late": 0,
     "settings_sha256": ...}
    `not_tested` counts the models the API lists and those with a fingerprint in this repository.
    `opened` names each opened link by the run, the attempt and the place in that run's `requests` (from 1). It stays
    in every later result, and what is known of it is published in privacy-test-opened.json.
    `links_opened` counts the links of every run since `links_since_run`, and is null when the record cannot be read.
    `settings_sha256` changes with anything in the settings.
"""
import argparse
import base64
import datetime
import hashlib
import hmac
import http.client
import itertools
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import zlib

import check_receipt
import signed_runs

VERSION = 1
SETTINGS = "privacy-test-settings"   # the folder of the settings that were replaced
SETTINGS_FILE = re.compile(r"runs-([0-9]+)-to-([0-9]+)\.json")
EXPLAINED = "privacy-test-opened.json"   # what is known of each opened link, once there is one
HIDDEN = ("hosts", "hosts_before", "opened", "skip")   # what published settings give only the SHA-256 of
DAILY = signed_runs.Daily(
    workflow=".github/workflows/privacy-test.yml",
    signed_file="sha256:2d7b422cf10500387ef8757fb09b64a0bb097952230a987ea18fc04f971bb482",   # privacy-test.txt
    first_day=datetime.date(2026, 12, 30),
    no_part=(".git", "LICENSE", "README.md", EXPLAINED, "scripts/", "tests/", "daily", "make_fingerprint.py",
             "check_audio.py", "check_decision.py", "check_image.py", "check_mesh.py", "check_model.py", "check_ocr.py",
             "check_transcription.py", "check_video.py"),
    grows=("fingerprints/", SETTINGS + "/"))
ENDPOINTS = {"chat": "/chat/completions", "decision": "/decisions"}
FIELDS = {"chat": {"messages", "max_tokens", "temperature", "stream", "cache_salt"}, "decision": {"state", "questions"}}
ATTEMPTS = 10   # how many attempts of one run, and
REQUESTS = 60   # how many requests of one attempt, can have sent a link
BROWSER = {"User-Agent": "Mozilla/5.0"}
CHOICE = re.compile(r"\[\[([^\[\]]*)\]\]")
WORD = re.compile(r"\{([a-z]+)(\d?)\}")
ADDRESS = re.compile(r"https?://\{host([1-9])\}/[^{}]*\{token\}[^{}]*")   # of a link: the host is never written out


# ---------------------------------------------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------------------------------------------
def catalog():
    """Every model the API lists."""
    with check_receipt.response_to(urllib.request.Request(check_receipt.API + "/models"), 60) as response:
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
    """{model: "chat" or "decision"} of those this repository holds a fingerprint of, whatever the API lists."""
    folder, models = os.path.join(check_receipt.HERE, "fingerprints"), {}
    kinds = {"chat-first-token": "chat", "decision": "decision"}
    for name in os.listdir(folder):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                fingerprint = json.load(handle)
            if fingerprint["kind"] in kinds:
                models[fingerprint["model"]] = kinds[fingerprint["kind"]]
    return models


# ---------------------------------------------------------------------------------------------------------------
# The requests: everything in them follows from the settings, the run and the place, so a run needs no list of the links
# before it, and any request can be made again later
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
    """Stop a run whose links or texts could be known, or that a later run would not look for."""
    addresses = [ADDRESS.fullmatch(address) for address in settings["links"]]
    if not (1 <= settings["since_run"] <= run and 1 <= attempt <= ATTEMPTS
            and len(settings["key"]) >= 64 and 16 <= settings["length"] <= 64 and len(set(settings["letters"])) >= 16
            and addresses and all(match and int(match.group(1)) <= len(settings["hosts"]) for match in addresses)
            and not any(settings[name] == old[name] for _, old, _, _ in published() for name in ("key", "requests"))):
        raise ValueError("these settings do not make a test")


def token(settings, run, attempt, place):
    """The part of a link that is used once. Places from 1 are the requests', the others the links the run opens."""
    letters = settings["letters"]
    drawn = Draw(settings, "link", run, attempt, place).bytes()[:settings["length"]]
    return "".join(letters[byte % len(letters)] for byte in drawn)


def link_at(settings, address, one):
    """The link with the token `one` at an address. Published settings hold no host, and {host1} stays."""
    for number, host in enumerate(settings.get("hosts") or [], 1):
        address = address.replace("{host%d}" % number, host)
    return address.replace("{token}", one)


def link_to(settings, run, attempt, place):
    address = Draw(settings, "address", run, attempt, place).one(settings["links"])
    return link_at(settings, address, token(settings, run, attempt, place))


def own_links(settings, run, attempt):
    """{token: link}, one at every address."""
    tokens = [token(settings, run, attempt, -place) for place in range(len(settings["links"]))]
    return dict((one, link_at(settings, address, one)) for one, address in zip(tokens, settings["links"]))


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
    would, with no User-Agent that names this one. One the API refuses for its rate limit reached no model, and is sent
    again when the API says."""
    sent = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(check_receipt.API + path, data=sent, method="POST", headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with check_receipt.response_to(request, 300) as response:
        return sent, response.read()


def ask(model, kind, body, key, keys):
    """Send one request and check the receipt on its answer. A request that got no answer may have been read all the
    same, so it is never sent twice; one the API answered with an error of its own is, once."""
    entry = {"model": model, "kind": kind, "answered": False, "receipt": "none"}
    for last in (False, True):
        try:
            sent, received = post(ENDPOINTS[kind], body, key)
        except urllib.error.HTTPError as error:
            if not last and error.code >= 500:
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
    """{the token of a link: the number of the first record that it was opened}, page by page."""
    found, after = {}, 0
    while True:
        request = urllib.request.Request(settings["opened"] + str(after), headers=BROWSER)
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.loads(response.read())
        for number, opened in page["opened"]:
            found.setdefault(opened, number)
        if not page["more"]:
            return found
        last, after = after, max([after] + [number for number, _ in page["opened"]])
        if after == last:
            raise ValueError("the record says there is more and does not give it")


def looked_for(settings, run):
    """[(settings, first run, last run)] of every link a run looks for: those its own settings made, and those of the
    published settings before them, back to the first that are missing or whose hosts are not known. `hosts_before`
    gives the hosts of each and the number of the last record there was when they were replaced."""
    chain = [(settings, settings["since_run"], run)]
    for _, old, first, last in reversed(published()):
        kept = settings["hosts_before"].get(str(first))
        if last != chain[-1][1] - 1 or not kept:
            break
        chain.append((dict(old, hosts=kept["hosts"], last_record=kept["last_record"]), first, last))
    return chain


def opened_links(chain, found):
    """(the links in `found`, how many more were first opened after their settings were replaced), oldest first."""
    opened, late = [], 0
    for settings, first, last in reversed(chain):
        places = itertools.product(range(first, last + 1), range(1, ATTEMPTS + 1), range(1, REQUESTS + 1))
        for run, attempt, place in places:
            number = found.get(token(settings, run, attempt, place))
            if number is None:
                continue
            if number <= settings.get("last_record", number):
                opened.append({"run": run, "attempt": attempt, "request": place})
            else:
                late += 1
    return opened, late


# ---------------------------------------------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------------------------------------------
def read_settings(text):
    """The settings, from PRIVACY_TEST_SETTINGS."""
    return json.loads(zlib.decompress(base64.b64decode(text)))


def shown(settings):
    """The settings as the file that is published once new ones replace them, in their own order, which the draws
    follow."""
    hidden = check_receipt.canonical_json(dict((name, settings[name]) for name in HIDDEN))
    said = dict((name, value) for name, value in settings.items() if name not in HIDDEN)
    said["hidden_sha256"] = hashlib.sha256(hidden).hexdigest()
    return (json.dumps(said, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def settings_sha256(settings):
    return hashlib.sha256(shown(settings)).hexdigest()


def links_sha256(settings):
    """What the results before run 5 hold of their links, whose `settings_sha256` covers the hosts' names too."""
    made_of = json.dumps([settings[name] for name in ("key", "letters", "length")])
    return hashlib.sha256(made_of.encode("ascii")).hexdigest()


def published():
    """[(the file's SHA-256, its settings, the first run and the last that used them)], oldest first."""
    folder, files = os.path.join(check_receipt.HERE, SETTINGS), []
    for match in filter(None, map(SETTINGS_FILE.fullmatch, os.listdir(folder) if os.path.isdir(folder) else [])):
        with open(os.path.join(folder, match.group()), "rb") as handle:
            said = handle.read()
        files.append((hashlib.sha256(said).hexdigest(), json.loads(said), int(match.group(1)), int(match.group(2))))
    return sorted(files, key=lambda one: one[2])


# ---------------------------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------------------------
def run_test(settings, run, attempt, key, keys):
    check_settings(settings, run, attempt)
    chain, today = looked_for(settings, run), signed_runs.utc_today().isoformat()
    chance = random.SystemRandom()
    listed = sorted((model["id"], kind_of(model)) for model in catalog() if kind_of(model))
    covered = [one for one in listed if not any(word in one[0] for word in settings["skip"])][:REQUESTS]
    known = set(model for model, _ in listed) | set(fingerprinted())
    bodies = [request_for(settings, run, attempt, place, *one) for place, one in enumerate(covered, 1)]
    own = {}
    for made, _, _ in chain:
        own.update(own_links(made, run, attempt))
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
    opened, late = opened_links(chain, found or {})
    return {"version": VERSION, "date": today, "run": run, "attempt": attempt, "requests": entries,
            "not_tested": sorted(known - set(model for model, _ in covered)),
            "own_links_recorded": found is not None and set(own) <= set(found),
            "links_since_run": chain[-1][1], "links_opened": None if found is None else len(opened), "opened": opened,
            "opened_late": late, "settings_sha256": settings_sha256(settings)}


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


def explained():
    """{(run, attempt, request): what is known of it} of the opened links in privacy-test-opened.json."""
    try:
        with open(os.path.join(check_receipt.HERE, EXPLAINED), encoding="utf-8") as handle:
            return dict(((one["run"], one["attempt"], one["request"]), one["known"]) for one in json.load(handle))
    except FileNotFoundError:
        return {}


def place_of(link):
    return link["run"], link["attempt"], link["request"]


REQUIREMENTS = {
    "none-newly-opened": lambda result: set(map(place_of, result["opened"])) <= set(explained()),
    "record-works": lambda result: result["own_links_recorded"] and result["links_opened"] is not None,
    "all-tested": lambda result: bool(tested(result)) and not untested(result),
}


def described(result):
    count = result["links_opened"]
    lines = ["%s, run %d: test links opened since run %d: %s" % (
        result["date"], result["run"], result["links_since_run"], "COULD NOT BE READ" if count is None else count)]
    known = explained()
    lines += ["  opened: request %d of run %d, attempt %d: %s" % (
        link["request"], link["run"], link["attempt"], known.get(place_of(link)) or "NEW, not explained yet")
        for link in result["opened"]]
    if result.get("opened_late"):
        lines.append("  links first opened after their settings were replaced, when others could make them too: %d" % (
            result["opened_late"]))
    lines.append("  tested, each answer with a valid receipt: %s" % (", ".join(tested(result)) or "none"))
    lines += ["  not tested: " + line for line in untested(result)]
    if not result["own_links_recorded"]:
        lines.append("  the links this run opened itself were not all recorded, so an opened link could be missing")
    return lines


def settings_of(result, files):
    """(which file of `files` holds the settings a result was made with, what of them the result signed), or None."""
    for one in files:
        if one[0] == result["settings_sha256"]:
            return one, "links and texts"
        if result["run"] < 5 and links_sha256(one[1]) == result["links_sha256"]:
            return one, "links"
    return None


def left_out(result, before):
    """The opened links that the results in `before` name and this one, which could read the record, does not."""
    named = set(place_of(link) for one in before for link in one["opened"]) - set(map(place_of, result["opened"]))
    return ["  CHANGED: an earlier result names request %d of run %d, attempt %d as opened, and this one does not" % (
        request, run, attempt) for run, attempt, request in sorted(named) if result["links_opened"] is not None]


def about_settings(result, before, newest, files):
    """What became of the links and texts of a result, `before` being the result before it and `newest` the last one."""
    held, lines = settings_of(result, files), []
    if held:
        lines.append("  its %s are published: %s/runs-%d-to-%d.json" % (held[1], SETTINGS, held[0][2], held[0][3]))
    elif result["settings_sha256"] != newest["settings_sha256"]:
        lines.append("  its links and texts were replaced and are NOT in %s/" % SETTINGS)
    if before and result["settings_sha256"] != before["settings_sha256"] and not settings_of(before, files):
        lines.append("  CHANGED: the settings of the runs before this one were replaced and are not published")
    if before and result["links_since_run"] > before["links_since_run"]:
        lines.append("  CHANGED: links that runs before this one sent are no longer looked for")
    return lines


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
        result = run_test(read_settings(text), run, attempt, key, keys)
    except Exception as error:  # an error's text can hold a link, so only its kind is printed
        sys.exit("The test could not run: %s" % type(error).__name__)
    with open(args.result, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
    print("The test ran.")
    return 0


def _report(args):
    signed, files = signed_runs.read(args.result), published()
    results = [result for result, _ in signed]
    for place, (result, certificate) in enumerate(signed):
        lines = described(result)
        if certificate:
            before = results[place - 1] if place else None
            lines += left_out(result, results[:place]) + DAILY.ran(certificate)
            lines += about_settings(result, before, results[-1], files)
        print("\n".join(lines))
    if not (signed and signed[0][1] is None):
        print("\n".join(DAILY.missing(signed)))
    if signed and signed[0][1] and not settings_of(results[-1], files):
        print("links and texts still in use, published when new ones replace them: those since run %d" % next(
            result["run"] for result in results if result["settings_sha256"] == results[-1]["settings_sha256"]))
    return 0 if results and (not args.require or all(map(REQUIREMENTS[args.require], results))) else 1


def _requests(args):
    files, kinds, code = published(), fingerprinted(), 1
    for result, _ in signed_runs.read(args.result):
        if result["run"] != args.run:
            continue
        held = settings_of(result, files)
        if not held:
            sys.exit("The settings of run %d are not published in %s/." % (args.run, SETTINGS))
        print("Run %d, attempt %d, of %s. Its %s are the ones the signed result names." % (
            result["run"], result["attempt"], result["date"], held[1]))
        for place, entry in enumerate(result["requests"], 1):
            kind = entry.get("kind") or kinds[entry["model"]]
            body = request_for(held[0][1], result["run"], result["attempt"], place, entry["model"], kind)
            print("\nrequest %d, POST /v1%s" % (place, ENDPOINTS[kind]))
            print(json.dumps(body, ensure_ascii=False, indent=1))
        code = 0
    if code:
        print("There is no result of run %d in %s." % (args.run, args.result))
    return code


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
    two = sub.add_parser("run", help="the daily test, as " + DAILY.workflow + " runs it")
    two.add_argument("--result", required=True, help="the file to write the result to")
    three = sub.add_parser("report", help="say what the daily test found")
    three.add_argument("result", help="a result of `run`, or what `gh attestation verify --format json` printed")
    three.add_argument("--require", choices=sorted(REQUIREMENTS), help="exit 1 when this is not so")
    four = sub.add_parser("requests", help="make the requests of a run again, once its settings are published")
    four.add_argument("result", help="what `gh attestation verify --format json` printed")
    four.add_argument("--run", type=int, required=True, help="GitHub's number of the run, as `report` prints it")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):   # a request can hold any letter, and Windows writes a file in another code
        sys.stdout.reconfigure(encoding="utf-8")
    return {"send": _send, "run": _run, "report": _report, "requests": _requests}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
