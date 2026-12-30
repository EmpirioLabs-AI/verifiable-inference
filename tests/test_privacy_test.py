"""Offline tests of privacy_test.py, against a local server that stands in for the API and for the record of opened
links. Run with: python -m unittest discover -s tests"""
import base64
import contextlib
import datetime
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import zlib
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_receipt as rc  # noqa: E402
import privacy_test as pt  # noqa: E402
from test_check_receipt import KEYS, receipt_for  # noqa: E402

fingerprinted = pt.fingerprinted  # the cases below put a short list in its place


def model(name, category="text", endpoint="POST /v1/chat/completions", native=True):
    return {"id": name, "category": category, "native_inference": native, "supported_endpoints": [endpoint]}


MODELS = [model("beta-chat"), model("alpha-decision", "decision", "POST /v1/decisions"), model("gamma-chat"),
          model("skipme-chat"), model("a-picture", "image", "POST /v1/images/generations"),
          model("third-party-chat", native=False)]
COVERED = ["alpha-decision", "beta-chat", "gamma-chat"]


def in_the_log(run, text=None):
    """An entry of Sigstore's public log for a result that `run` signed. In a certificate, a byte that reads as the
    digit 0 follows the run's page."""
    page = ("https://run/%s" % run).encode()
    der = b"0\x82https://run/0" + pt.RUN_FIELD + bytes([4, len(page) + 2, 12, len(page)]) + page + b"0\x16\x06"
    pem = b"-----BEGIN CERTIFICATE-----\n%s-----END CERTIFICATE-----\n" % base64.encodebytes(der)
    spec = {"payloadHash": {}, "signatures": [{"signature": "x", "verifier": base64.b64encode(text or pem).decode()}]}
    return {"body": base64.b64encode(json.dumps({"kind": "dsse", "spec": spec}).encode()).decode(), "logIndex": 1}


class Server(http.server.BaseHTTPRequestHandler):
    """The API under /v1, Sigstore's public log under /log, the record of opened links everywhere else."""

    def log_message(self, *_):
        pass

    def answer(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        world, url = self.server.world, urllib.parse.urlsplit(self.path)
        world.clients.add(self.headers["User-Agent"])
        if url.path == "/v1/models":
            return self.answer(200, json.dumps({"data": MODELS}).encode())
        if url.path == "/the-list":
            if world.list_broken:
                return self.answer(*world.list_broken)
            after = int(urllib.parse.parse_qs(url.query)["after"][0])
            rest = [[number, opened] for number, opened in enumerate(world.opened, 1) if number > after]
            return self.answer(200, json.dumps({"opened": rest[:2], "more": len(rest) > 2}).encode())
        if url.path.startswith(world.records):
            world.opened.append(url.path.rsplit("/", 1)[-1])
        return self.answer(404, b"{}")

    def do_POST(self):
        world = self.server.world
        sent = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/log/"):
            asked = json.loads(sent)
            if world.log_broken:
                return self.answer(*world.log_broken)
            if self.path == "/log/index/retrieve" and asked == {"hash": pt.SIGNED_FILE}:
                return self.answer(200, json.dumps(list(world.log) * 2).encode())
            if self.path == "/log/log/entries/retrieve" and 1 <= len(asked["entryUUIDs"]) <= 10:
                return self.answer(200, json.dumps([{name: world.log[name]} for name in asked["entryUUIDs"]]).encode())
            return self.answer(400, b"{}")
        name = json.loads(sent)["model"]
        world.clients.add(self.headers["User-Agent"])
        world.asked.append((self.path, name, sent, self.headers["Authorization"]))
        how = world.answers.get(name, "good")
        if isinstance(how, list):
            how = how.pop(0) if len(how) > 1 else how[0]
        if how == "drop":
            self.close_connection = True
            return self.connection.close()
        if isinstance(how, int):
            return self.answer(how, b'{"error": {"code": "x"}}')
        body = json.dumps({"id": "1", "choices": []}, separators=(",", ":")).encode()
        if how == "no receipt":
            return self.answer(200, body)
        receipt = receipt_for(sent, body, model="another-model" if how == "wrong model" else name)
        return self.answer(200, body[:-1] + b',"receipt":' + json.dumps(receipt, separators=(",", ":")).encode() + b"}")


class World:
    """What the server was asked, and how it answers. It records an opened link whose path starts with `records`."""

    def __init__(self):
        self.asked, self.opened, self.answers, self.records, self.list_broken = [], [], {}, "/", None
        self.clients = set()
        self.log, self.log_broken = {}, None


class Case(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.world = self.world
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]
        for patch in (mock.patch.object(rc, "API", self.base + "/v1"), mock.patch.object(pt.time, "sleep"),
                      mock.patch.object(pt, "LOG", self.base + "/log"), mock.patch.object(pt, "RUNS", "https://run/"),
                      mock.patch.object(rc, "load_keys", lambda source="pinned": KEYS),
                      mock.patch.object(pt, "fingerprinted", lambda: ["beta-chat", "retired-chat"])):
            patch.start()
            self.addCleanup(patch.stop)
        self.settings = {
            "key": "ab" * 32, "since_run": 3, "minutes": 20, "letters": "abcdefghjkmnpqrstuvwxyz23456789", "length": 20,
            "links": [self.base + "/files/{token}", self.base + "/d/{token}"], "opened": self.base + "/the-list?after=",
            "skip": ["skipme"], "words": {"digit": "0123456789", "name": ["Ana", "Bo", "Cy", "Di"]},
            "requests": {
                "chat": [{"messages": [{"role": "user", "content": "[[Hi|Hello]] {name1}, secret wording {digit}{digit} at {link}"}],
                          "max_tokens": {"one_of": [64, 128]}, "temperature": {"one_of": [None, 0.5]},
                          "cache_salt": "{random}"}],
                "decision": [{"state": "Secret wording: see {link}", "questions": {"urgent": {"type": "noul"}}}]}}

    def run_test(self, run=5, attempt=1):
        return pt.run_test(self.settings, "f" * 64, run, attempt, "sk-secret", KEYS)

    def secrets(self):
        return [self.base, "the-list", "ab" * 32, "ecret wording", "sk-secret"]

    def command(self, *args, **environment):
        out = io.StringIO()
        text = base64.b64encode(zlib.compress(json.dumps(self.settings).encode())).decode()
        environment = dict({"EMPIRIOLABS_API_KEY": "sk-secret", "PRIVACY_TEST_SETTINGS": text, "GITHUB_RUN_NUMBER": "5",
                            "GITHUB_RUN_ATTEMPT": "1"}, **environment)
        with mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = pt.main(list(args))
            except SystemExit as stopped:
                code = stopped.code
                if isinstance(code, str):
                    out.write(code)
                    code = 1
        return code, out.getvalue()


class Run(Case):
    def test_every_covered_model_gets_one_request_with_a_link_of_its_own(self):
        result = self.run_test()
        self.assertEqual([entry["model"] for entry in result["requests"]], COVERED)
        self.assertEqual(sorted(name for _, name, _, _ in self.world.asked), COVERED)
        links = set()
        for path, name, sent, authorization in self.world.asked:
            place = COVERED.index(name) + 1
            entry = result["requests"][place - 1]
            self.assertEqual(path, "/v1/decisions" if name == "alpha-decision" else "/v1/chat/completions")
            self.assertEqual(entry, {"model": name, "answered": True, "receipt": "valid"})
            link = pt.link_to(self.settings, 5, 1, place)
            self.assertIn(link, sent.decode())
            links.add(link)
            self.assertEqual(authorization, "Bearer sk-secret")
        self.assertEqual(len(links), 3)
        self.assertEqual((result["run"], result["attempt"], result["links_since_run"]), (5, 1, 3))
        self.assertEqual((result["own_links_recorded"], result["links_opened"], result["opened"]), (True, 0, []))
        self.assertEqual(result["not_tested"], ["retired-chat", "skipme-chat"])  # the first is only in fingerprints/

    def test_a_run_opens_one_link_of_its_own_at_every_address(self):
        self.run_test()
        own = pt.own_links(self.settings, 5, 1)
        self.assertEqual(self.world.opened, list(own))
        self.assertEqual([link.replace(token, "{token}") for token, link in own.items()], self.settings["links"])
        self.assertFalse(set(own) & set(pt.token(self.settings, 5, 1, place) for place in range(1, 61)))

    def test_requests_go_out_in_an_order_and_at_moments_nobody_can_tell(self):
        with mock.patch.object(pt.random, "SystemRandom") as chance:
            chance.return_value.sample.side_effect = lambda these, count: list(these)[::-1]
            chance.return_value.uniform.side_effect = [900, 30, 600]
            waits = []
            pt.time.sleep.side_effect = waits.append
            self.run_test()
        self.assertEqual([name for _, name, _, _ in self.world.asked], COVERED[::-1])
        self.assertEqual([round(wait, -1) for wait in waits], [30, 600, 900])
        self.assertEqual([call.args for call in chance.return_value.uniform.call_args_list], [(0, 1200)] * 3)

    def test_an_opened_link_is_named_whichever_run_sent_it(self):
        for run, attempt, place in ((3, 1, 2), (4, 2, 1), (5, 1, 3)):
            self.world.opened.append(pt.token(self.settings, run, attempt, place))
        self.world.opened += ["somethingelse", pt.token(self.settings, 2, 1, 1), *pt.own_links(self.settings, 4, 1)]
        result = self.run_test()
        self.assertEqual(result["links_opened"], 3)
        self.assertEqual(result["opened"], [{"run": 3, "attempt": 1, "request": 2}, {"run": 4, "attempt": 2, "request": 1},
                                            {"run": 5, "attempt": 1, "request": 3}])
        self.assertTrue(result["own_links_recorded"])

    def test_a_record_that_misses_one_of_the_runs_own_links_or_cannot_be_read_is_said(self):
        for records in ("/none/", "/files/", "/d/"):
            self.world.records = records
            self.world.opened.clear()
            result = self.run_test()
            self.assertEqual((result["own_links_recorded"], result["links_opened"]), (False, 0))
            self.assertTrue(any("not all recorded" in line for line in pt.described(result)))
        self.world.records = "/"
        for broken in ((500, b""), (200, b"<html>"), (200, b"[]"), (200, b"{}"), (200, b'{"opened": []}'),
                       (200, b'{"opened": [], "more": true}'), (200, b'{"opened": [[1, "a"]], "more": true}')):
            self.world.list_broken = broken  # the last two would never end
            result = self.run_test()
            self.assertEqual((result["own_links_recorded"], result["links_opened"], result["opened"]), (False, None, []))
            self.assertIn("COULD NOT BE READ", pt.described(result)[0])

    def test_an_answer_without_a_valid_receipt_for_the_model_does_not_count(self):
        self.world.answers = {"beta-chat": "no receipt", "gamma-chat": "wrong model", "alpha-decision": 402}
        result = self.run_test()
        self.assertEqual([(e["answered"], e["receipt"], e.get("why")) for e in result["requests"]],
                         [(False, "none", "HTTP 402"), (True, "not valid", None), (True, "not valid", None)])
        self.assertEqual(pt.untested(result), ["alpha-decision: HTTP 402", "beta-chat: receipt not valid",
                                               "gamma-chat: receipt not valid", "retired-chat: no request",
                                               "skipme-chat: no request"])
        self.assertEqual(len(self.world.asked), 3)  # a refusal is final

    def test_only_a_request_refused_for_the_moment_is_sent_again_and_only_once(self):
        self.world.answers = {"alpha-decision": [503, "good"], "beta-chat": [429], "gamma-chat": ["drop", "good"]}
        result = self.run_test()
        asked = [name for _, name, _, _ in self.world.asked]
        self.assertEqual([asked.count(name) for name in COVERED], [2, 2, 1])
        self.assertEqual([(e["answered"], e.get("why")) for e in result["requests"]],
                         [(True, None), (False, "HTTP 429"), (False, "no answer")])

    def refused(self, run=5, attempt=1, **changes):
        self.world.asked.clear()
        self.world.opened.clear()
        with mock.patch.dict(self.settings, changes), self.assertRaises(ValueError):
            self.run_test(run, attempt)
        self.assertEqual((self.world.asked, self.world.opened), ([], []))

    def test_nothing_is_sent_with_links_that_can_be_guessed_or_that_no_later_run_looks_for(self):
        self.run_test(run=3, attempt=pt.ATTEMPTS)
        self.refused(attempt=pt.ATTEMPTS + 1)
        self.refused(attempt=0)
        self.refused(run=2)  # before the first run whose links count
        links = self.settings["links"]
        for changes in ({"since_run": 0}, {"length": 15}, {"length": 65}, {"letters": "ab" * 20}, {"key": "ab"},
                        {"links": []}, {"links": links + [self.base + "/same-every-day"]}):
            self.refused(**changes)

    def test_nothing_is_sent_when_a_model_would_not_get_its_link_or_a_request_says_more_than_it_should(self):
        chat, decision = self.settings["requests"]["chat"][0], self.settings["requests"]["decision"][0]
        no_link = [{"role": "user", "content": "Hi"}]
        for template in (dict(chat, messages=no_link), dict(chat, messages=no_link, cache_salt="{link}"),
                         dict(chat, metadata={"test": True}), dict(chat, model="another-model")):
            self.refused(requests={"chat": [template], "decision": [decision]})
        for template in (dict(decision, state="Hi"), dict(decision, state="Hi", questions={"{link}": {}}),
                         dict(decision, user="tester")):
            self.refused(requests={"chat": [chat], "decision": [template]})


class Requests(Case):
    def test_a_request_can_be_made_again_from_the_settings_and_no_two_are_alike(self):
        self.run_test()
        for _, name, sent, _ in self.world.asked:
            place = COVERED.index(name) + 1
            kind = "decision" if name == "alpha-decision" else "chat"
            again = pt.request_for(self.settings, 5, 1, place, name, kind)
            self.assertEqual(json.dumps(again).encode(), sent)
        tokens = set(pt.token(self.settings, run, attempt, place)
                     for run in range(1, 30) for attempt in (1, 2) for place in range(10))
        self.assertEqual(len(tokens), 29 * 2 * 10)
        self.assertNotIn(pt.token(dict(self.settings, key="cd" * 32), 5, 1, 1), tokens)

    def test_no_request_names_this_program(self):
        self.run_test()
        self.assertEqual(len(self.world.clients), 2)  # Python's own name, and the browser's for the links
        for client in self.world.clients:
            self.assertRegex(client, r"^(Python-urllib/3\.\d+|Mozilla/5\.0)$")

    def test_the_models_with_a_fingerprint_are_known_whatever_the_api_lists(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        os.makedirs(os.path.join(folder, "fingerprints", "some-voice"))
        for name, kind in (("a-chat", "chat-first-token"), ("a-decision", "decision"), ("a-picture", "image")):
            with open(os.path.join(folder, "fingerprints", name + ".json"), "w", encoding="utf-8") as handle:
                json.dump({"kind": kind, "model": name}, handle)
        with mock.patch.object(rc, "HERE", folder):
            self.assertEqual(sorted(fingerprinted()), ["a-chat", "a-decision"])

    def test_a_template_is_filled(self):
        words = {"name": ["Ana", "Bo", "Cy", "Di"], "digit": "0123456789"}
        seen = set()
        for run in range(60):
            draw = pt.Draw(self.settings, "x", run)
            made = pt.fill({"a": "[[one|two [[three|four]]]] {name1} {name1} {link} {unknown} {\"x\": 1}", "b": {"one_of": [None, 7]},
                            "c": [{"one_of": [True, False]}], "d": 1.5, "e": "{digit}{digit}", "f": "{random}"},
                           draw, words, "L", {})
            words_made = made["a"].split(" ")
            self.assertEqual(words_made[-6:], [words_made[-6], words_made[-6], "L", "{unknown}", '{"x":', "1}"])
            self.assertIn(words_made[-6], words["name"])
            self.assertNotIn("[[", made["a"])
            self.assertIn(made.get("b", "left out"), (7, "left out"))
            self.assertRegex(made["f"], "^[0-9a-f]{32}$")
            seen.add((made["a"].split(" ")[0], "b" in made, made["c"][0], made["e"][0] == made["e"][1]))
        self.assertEqual({s[0] for s in seen}, {"one", "two"})
        self.assertEqual([{s[n] for s in seen} for n in (1, 2, 3)], [{True, False}] * 3)


class Command(Case):
    def run_to_file(self, **environment):
        path = os.path.join(tempfile.mkdtemp(), "result.json")
        code, said = self.command("run", "--result", path, **environment)
        if not os.path.exists(path):
            return code, said, None
        with open(path, encoding="utf-8") as handle:
            return code, said, handle.read()

    def test_a_run_writes_a_result_that_holds_and_prints_nothing_secret(self):
        code, said, written = self.run_to_file()
        self.assertEqual(code, 0)
        result = json.loads(written)
        self.assertEqual(result["settings_sha256"], hashlib.sha256(json.dumps(self.settings).encode()).hexdigest())
        self.assertEqual(written.count("\n"), 0)  # one line, as the workflow hands it on
        tokens = [pt.token(self.settings, 5, 1, place) for place in range(-1, 4)]
        for secret in self.secrets() + tokens:
            self.assertNotIn(secret, said + written)

    def test_a_run_that_breaks_prints_nothing_secret(self):
        said = ""
        for broken in ({"links": ["not a link {token}"]}, {"links": []}, {"requests": {}}, {"letters": ""}, {"key": None}):
            with mock.patch.dict(self.settings, broken):  # urllib names the whole link in its error
                code, more, written = self.run_to_file()
            self.assertEqual((code, written), (1, None))
            said += more
        for text in ("no settings", "", base64.b64encode(b"x").decode()):
            code, more, written = self.run_to_file(PRIVACY_TEST_SETTINGS=text)
            self.assertEqual((code, written), (1, None))
            said += more
        with mock.patch.object(pt, "run_test", side_effect=ValueError("unknown url type: %s" % self.base)):
            code, more, written = self.run_to_file()
        self.assertEqual((code, more, written), (1, "The test could not run: ValueError", None))
        said += more
        for secret in self.secrets() + ["not a link", "no settings"]:
            self.assertNotIn(secret, said)
        self.assertNotIn("Traceback", said)

    def test_a_key_pasted_with_its_line_end_works_and_is_not_printed(self):
        code, said, _ = self.run_to_file(EMPIRIOLABS_API_KEY="sk-secret\n")
        self.assertEqual((code, said), (0, "The test ran.\n"))
        self.assertEqual({authorization for _, _, _, authorization in self.world.asked}, {"Bearer sk-secret"})

    def report(self, said, *requirement, encoding="utf-8"):
        path = os.path.join(tempfile.mkdtemp(), "r.json")
        with open(path, "w", encoding=encoding) as handle:
            json.dump(said, handle)
        return self.command("report", path, *requirement)

    def test_the_report_and_what_it_requires(self):
        good = dict(self.run_test(), not_tested=[])

        def met(**changes):
            result = dict(good, **changes)
            return [name for name in sorted(pt.REQUIREMENTS) if self.report(result, "--require", name)[0] == 0]

        code, said = self.report(good)
        self.assertEqual(code, 0)
        self.assertIn("test links opened since run 3: 0", said)
        self.assertIn("alpha-decision, beta-chat, gamma-chat", said)
        self.assertEqual(met(), ["all-tested", "none-opened", "record-works"])
        opened = {"links_opened": 1, "opened": [{"run": 4, "attempt": 1, "request": 2}]}
        self.assertIn("opened: request 2 of run 4", self.report(dict(good, **opened))[1])
        self.assertEqual(met(**opened), ["all-tested", "record-works"])
        self.assertEqual(met(links_opened=None), ["all-tested", "none-opened"])
        self.assertEqual(met(own_links_recorded=False), ["all-tested", "none-opened"])
        self.assertEqual(met(not_tested=["a-chat"]), ["none-opened", "record-works"])
        self.assertEqual(met(requests=[]), ["none-opened", "record-works"])
        self.assertEqual(met(requests=good["requests"][1:] + [dict(good["requests"][0], receipt="not valid")]),
                         ["none-opened", "record-works"])

    def verified(self, logged, run, commit, signer=None, **changes):
        """One of the entries `gh attestation verify --format json` prints."""
        result = dict(self.result, run=run, date="2020-01-01", **changes)  # the day is taken from the signature
        return {"attestation": {}, "verificationResult": {
            "signature": {"certificate": {"sourceRepositoryDigest": commit, "buildSignerDigest": signer or commit,
                                          "runInvocationURI": "https://run/%d" % run}},
            "verifiedTimestamps": [{"type": "Tlog", "timestamp": logged}], "statement": {"predicate": result}}}

    def test_the_report_reads_what_github_prints_and_names_the_days_without_a_result(self):
        self.result = self.run_test()
        said = [self.verified("2027-01-02T09:00:00Z", 7, "c"), self.verified("2026-12-30T23:30:00-07:00", 3, "b"),
                self.verified("2026-12-30T12:00:00Z", 1, "a"), self.verified("2027-01-03T01:00:00+02:00", 8, "a", "d")]
        for encoding in ("utf-8", "utf-16"):  # what a shell's > may write
            with mock.patch.object(pt, "changed_since", {"a": [], "b": ["check_receipt.py", "x.py"], "c": None}.get), \
                    mock.patch.object(pt, "utc_today", lambda: datetime.date(2027, 1, 5)):
                code, out = self.report(said, encoding=encoding)
            self.assertEqual(code, 0)
            self.assertEqual([line for line in out.splitlines() if "tested" not in line], [
                "2026-12-30, run 1: test links opened since run 3: 0", "  commit a, the same code as here", "  https://run/1",
                "2026-12-31, run 3: test links opened since run 3: 0",
                "  commit b, NOT the same code as here: check_receipt.py, x.py", "  https://run/3",
                "2027-01-02, run 7: test links opened since run 3: 0",
                "  commit c, to compare its code with this code, run `report` in a git clone that holds it", "  https://run/7",
                "2027-01-02, run 8: test links opened since run 3: 0",
                "  commit a, NOT the same code as here: its workflow is from commit d", "  https://run/8",
                "days without a result: 2027-01-01, 2027-01-03, 2027-01-04",
                "results missing here: none (Sigstore's public log has 0)"])

    def test_the_report_names_a_signed_result_that_github_did_not_give(self):
        self.result = self.run_test()
        said = [self.verified("2026-12-30T12:00:00Z", run, "a") for run in range(1, 13)]
        self.world.log = dict(("entry-%d" % run, in_the_log(run)) for run in range(1, 13))
        self.world.log["no certificate"] = in_the_log(1, b"-----BEGIN PUBLIC KEY-----")
        self.world.log["another kind"] = {"body": base64.b64encode(b'{"kind": "hashedrekord", "spec": {"signature": {}}}').decode()}
        last = "results missing here: %s (Sigstore's public log has %d)"
        self.assertEqual(self.report(said)[1].splitlines()[-1], last % ("none", 12))
        self.assertEqual(self.report(said[:2] + said[3:11])[1].splitlines()[-1], last % ("https://run/12, https://run/3", 12))
        with mock.patch.object(pt, "RUNS", "https://ours/"):
            self.assertEqual(self.report(said)[1].splitlines()[-1], last % ("none", 0))
        for self.world.log_broken in ((500, b"{}"), (200, b"no JSON"), (200, b'["x"]'), (200, b"[[]]"), (200, b"{}{}")):
            code, out = self.report(said)
            self.assertEqual((code, out.splitlines()[-1]), (
                0, "results missing here: not known, Sigstore's public log could not be read"))

    def test_the_report_says_when_earlier_links_are_no_longer_looked_for(self):
        self.result = self.run_test()
        other = pt.links_sha256(dict(self.settings, key="cd" * 32))
        self.assertNotEqual(other, self.result["links_sha256"])
        said = [self.verified("2026-12-30T12:00:00Z", 1, "a"), self.verified("2026-12-31T12:00:00Z", 2, "a"),
                self.verified("2027-01-01T12:00:00Z", 3, "a", links_sha256=other),
                self.verified("2027-01-02T12:00:00Z", 4, "a", links_sha256=other),
                self.verified("2027-01-03T12:00:00Z", 5, "a", links_sha256=other, links_since_run=4)]
        out = self.report(said)[1].splitlines()
        changed = [n for n, line in enumerate(out) if line.startswith("  CHANGED")]
        self.assertEqual([out[n - 1] for n in changed], ["  https://run/3", "  https://run/5"])

    def test_no_result_is_no_good_result(self):
        with mock.patch.object(pt, "utc_today", lambda: datetime.date(2027, 1, 1)):
            for requirement in ((), ("--require", "none-opened")):
                code, out = self.report([], *requirement)
                self.assertEqual((code, out.splitlines()[0]), (1, "days without a result: 2026-12-30, 2026-12-31"))
        with mock.patch.object(pt, "utc_today", lambda: pt.FIRST_DAY):
            code, out = self.report([])
            self.assertEqual((code, out.splitlines()[0]), (1, "days without a result: none"))

    def test_only_code_a_run_uses_counts_as_changed(self):
        clone = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, clone, True)
        # In a git hook these variables name the repository the hook runs for, and git would work on that one.
        outside = dict((name, value) for name, value in os.environ.items() if not name.startswith("GIT_"))
        environment = mock.patch.dict(os.environ, outside, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

        def git(*args):
            return subprocess.run(["git", "-C", clone, "-c", "user.name=x", "-c", "user.email=x@example.com", *args],
                                  check=True, capture_output=True, text=True).stdout.strip()

        def write(name, text):
            path = os.path.join(clone, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

        git("init", "-q")
        no_part = ["README.md", "LICENSE", "fingerprints/a.json", "tests/t.py", "scripts/s.py", ".github/workflows/test.yml"]
        part = [pt.WORKFLOW, "check_receipt.py", "keys/receipt-keys.json", "privacy_test.py"]
        for name in no_part + part:
            write(name, "1\n")
        git("add", "-A")
        git("commit", "-q", "-m", "one")
        ran = git("rev-parse", "HEAD")
        with mock.patch.object(rc, "HERE", clone):
            for name in no_part:
                write(name, "2\n")
            git("commit", "-q", "-a", "-m", "two")
            self.assertEqual(pt.changed_since(ran), [])
            for name in part:
                write(name, "2\n")
            write("random.py", "a file that would run in place of Python's own\n")
            git("add", "-A")
            self.assertEqual(sorted(pt.changed_since(ran)), sorted(part + ["random.py"]))
            self.assertIsNone(pt.changed_since("0" * 40))
        with mock.patch.object(rc, "HERE", tempfile.mkdtemp()):
            self.assertIsNone(pt.changed_since(ran))
        with mock.patch.object(pt.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(pt.changed_since(ran))

    def send(self, body, encoding="utf-8"):
        path = os.path.join(tempfile.mkdtemp(), "request.json")
        with open(path, "w", encoding=encoding) as handle:
            json.dump(body, handle)
        return self.command("send", path, "--link", "https://mine.example/x", PRIVACY_TEST_SETTINGS="")

    def test_your_own_test_sends_your_request_and_nothing_else(self):
        chat = {"model": "beta-chat", "messages": [{"role": "user", "content": "My note: {link}."}], "max_tokens": 9}
        code, said = self.send(chat)
        self.assertEqual((code, said.splitlines()[0]), (0, "beta-chat: answered, receipt valid"))
        path, _, sent, authorization = self.world.asked[0]
        self.assertEqual((path, authorization), ("/v1/chat/completions", "Bearer sk-secret"))
        self.assertEqual(sent.decode(), json.dumps(chat).replace("{link}", "https://mine.example/x"))
        self.assertEqual(self.send({"model": "alpha-decision", "state": "{link}", "questions": {}}, "utf-8-sig")[0], 0)
        self.assertEqual(self.world.asked[1][0], "/v1/decisions")
        self.assertEqual(json.loads(self.world.asked[1][2])["state"], "https://mine.example/x")
        self.assertEqual(self.world.opened, [])
        self.assertEqual({client.split("/")[0] for client in self.world.clients}, {"Python-urllib"})
        self.world.answers = {"beta-chat": "no receipt"}
        self.assertEqual(self.send(chat)[0], 1)

    def test_your_own_test_is_not_sent_without_a_place_for_the_link_or_to_a_model_it_does_not_cover(self):
        for name, text in (("beta-chat", "My note."), ("third-party-chat", "{link}"), ("a-picture", "{link}"), ("x", "{link}")):
            self.assertEqual(self.send({"model": name, "messages": [{"role": "user", "content": text}]})[0], 1)
        self.assertEqual(self.world.asked, [])


@unittest.skipUnless(os.path.exists(os.path.join(rc.HERE, *pt.WORKFLOW.split("/"))), "a copy without the workflow")
class Published(unittest.TestCase):
    """What the workflow signs is what the README checks."""

    def setUp(self):
        with open(os.path.join(rc.HERE, *pt.WORKFLOW.split("/")), encoding="utf-8") as handle:
            self.workflow = handle.read()
        with open(os.path.join(rc.HERE, "README.md"), encoding="utf-8") as handle:
            self.readme = handle.read()
        names = re.split(r"(?m)^  (\w+):\n", self.workflow[self.workflow.index("\njobs:\n"):])
        self.jobs = dict(zip(names[1::2], names[2::2]))

    def test_every_result_is_signed_for_the_one_file_that_never_changes(self):
        with open(os.path.join(rc.HERE, "privacy-test.txt"), "rb") as handle:
            digest = hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual("sha256:" + digest, pt.SIGNED_FILE)
        self.assertIn("subject-digest: sha256:%s\n" % digest, self.jobs["sign"])
        self.assertIn("gh attestation verify privacy-test.txt --repo EmpirioLabs-AI/verifiable-inference ", self.readme)
        self.assertIn('--cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/%s@refs/heads/main"' % pt.WORKFLOW,
                      self.readme)
        predicate_type = re.search(r"predicate-type: (\S+)", self.jobs["sign"]).group(1)
        self.assertIn('--predicate-type "%s"' % predicate_type, self.readme)
        self.assertRegex(predicate_type, r"^https://[A-Za-z0-9./-]+$")   # GitHub gives no result of a type with # or _

    def test_the_job_that_holds_the_secrets_runs_no_action_and_no_other_job_holds_them(self):
        self.assertEqual(list(self.jobs), ["due", "test", "sign", "result"])
        self.assertEqual([name for name, job in self.jobs.items() if "secrets." in job], ["test"])
        self.assertEqual([name for name, job in self.jobs.items() if "uses:" in job], ["sign"])
        self.assertEqual([name for name, job in self.jobs.items() if "id-token:" in job], ["sign"])
        self.assertNotIn("run:", self.jobs["sign"])

    def test_each_thing_a_result_must_say_has_a_step_of_its_own(self):
        steps = re.findall(r"- name: (.+)\n(?: {8}if: .+\n)? {8}run: python3 privacy_test.py report result.json --require (\S+)\n",
                           self.jobs["result"] + "\n")
        self.assertEqual(steps, [("No opened test link was found", "none-opened"),
                                 ("The record of opened links works", "record-works"),
                                 ("Every model was tested", "all-tested")])


if __name__ == "__main__":
    unittest.main()
