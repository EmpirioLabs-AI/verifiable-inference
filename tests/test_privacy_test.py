"""Offline tests of privacy_test.py, against a local server that stands in for the API and for the record of opened
links. Run with: python -m unittest discover -s tests"""
import base64
import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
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
import signed_runs as sr  # noqa: E402
from test_check_receipt import KEYS, receipt_for  # noqa: E402
from test_signed_runs import saved, verified  # noqa: E402

fingerprinted = pt.fingerprinted  # the cases below put a short list in its place


def model(name, category="text", endpoint="POST /v1/chat/completions", native=True):
    return {"id": name, "category": category, "native_inference": native, "supported_endpoints": [endpoint]}


MODELS = [model("beta-chat"), model("alpha-decision", "decision", "POST /v1/decisions"), model("gamma-chat"),
          model("skipme-chat"), model("a-picture", "image", "POST /v1/images/generations"),
          model("third-party-chat", native=False)]
COVERED = ["alpha-decision", "beta-chat", "gamma-chat"]


class Server(http.server.BaseHTTPRequestHandler):
    """The API under /v1, the record of opened links everywhere else."""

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


class Case(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.world = self.world
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.host = "127.0.0.1:%d" % self.server.server_address[1]
        self.base, self.folder = "http://" + self.host, tempfile.mkdtemp()   # of the settings published so far
        self.addCleanup(shutil.rmtree, self.folder, True)
        for patch in (mock.patch.object(rc, "API", self.base + "/v1"), mock.patch.object(pt.time, "sleep"),
                      mock.patch.object(sr, "_ask_log", lambda path, question: []),
                      mock.patch.object(rc, "load_keys", lambda source="pinned": KEYS),
                      mock.patch.object(pt, "SETTINGS", self.folder),
                      mock.patch.object(pt, "fingerprinted", lambda: {"beta-chat": "chat", "retired-chat": "chat"})):
            patch.start()
            self.addCleanup(patch.stop)
        self.settings = {
            "key": "ab" * 32, "since_run": 3, "minutes": 20, "letters": "abcdefghjkmnpqrstuvwxyz23456789", "length": 20,
            "hosts": [self.host], "links": ["http://{host1}/files/{token}", "http://{host1}/d/{token}"],
            "opened": self.base + "/the-list?after=", "hosts_before": {},
            "skip": ["skipme"], "words": {"digit": "0123456789", "name": ["Ana", "Bo", "Cy", "Di"]},
            "requests": {
                "chat": [{"messages": [{"role": "user", "content": "[[Hi|Hello]] {name1}, secret wording {digit}{digit} at {link}"}],
                          "max_tokens": {"one_of": [64, 128]}, "temperature": {"one_of": [None, 0.5]},
                          "cache_salt": "{random}"}],
                "decision": [{"state": "Secret wording: see {link}", "questions": {"urgent": {"type": "noul"}}}]}}

    def run_test(self, run=5, attempt=1):
        return pt.run_test(self.settings, run, attempt, "sk-secret", KEYS)

    def secrets(self):
        return [self.host, "the-list", "ab" * 32, "ecret wording", "sk-secret"]

    def replace(self, last, publish=True, **changes):
        """New settings in place of the old ones, which were used up to run `last`, as tools of EmpirioLabs do it."""
        old, kept = self.settings, {"hosts": self.settings["hosts"], "last_record": len(self.world.opened)}
        texts = json.loads(json.dumps(old["requests"]).replace("ecret wording", "ecret wording again"))
        if publish:
            with open(os.path.join(self.folder, "runs-%d-to-%d.json" % (old["since_run"], last)), "wb") as handle:
                handle.write(pt.shown(old))
        self.settings = dict(old, **dict({
            "key": "cd" * 32, "letters": "ABCDEFGHJKMNPQRSTUVWXYZ23456789", "length": 24, "since_run": last + 1,
            "links": ["http://{host1}/new/{token}"], "words": {"digit": "13579", "name": ["Eve", "Fay"]}, "requests": texts,
            "hosts_before": dict(old["hosts_before"], **{str(old["since_run"]): kept})}, **changes))
        return old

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
            self.assertEqual(entry, {"model": name, "kind": "decision" if name == "alpha-decision" else "chat",
                                     "answered": True, "receipt": "valid"})
            link = pt.link_to(self.settings, 5, 1, place)
            self.assertIn(link, sent.decode())
            links.add(link)
            self.assertEqual(authorization, "Bearer sk-secret")
        self.assertEqual(len(links), 3)
        self.assertEqual((result["run"], result["attempt"], result["links_since_run"]), (5, 1, 3))
        self.assertEqual([result[name] for name in ("own_links_recorded", "links_opened", "opened", "opened_late")],
                         [True, 0, [], 0])
        self.assertEqual(result["not_tested"], ["retired-chat", "skipme-chat"])  # the first is only in fingerprints/

    def test_a_run_opens_one_link_of_its_own_at_every_address(self):
        self.run_test()
        own = pt.own_links(self.settings, 5, 1)
        self.assertEqual(self.world.opened, list(own))
        self.assertEqual([link.replace(token, "{token}").replace(self.host, "{host1}") for token, link in own.items()],
                         self.settings["links"])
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

    def test_only_a_request_that_was_answered_with_an_error_is_sent_again_and_only_once(self):
        self.world.answers = {"alpha-decision": [503, "good"], "beta-chat": [502], "gamma-chat": ["drop", "good"]}
        result = self.run_test()
        asked = [name for _, name, _, _ in self.world.asked]
        self.assertEqual([asked.count(name) for name in COVERED], [2, 2, 1])
        self.assertEqual([(e["answered"], e.get("why")) for e in result["requests"]],
                         [(True, None), (False, "HTTP 502"), (False, "no answer")])

    def test_a_request_over_the_rate_limit_waits_for_its_turn(self):
        self.world.answers = {"alpha-decision": [429, 429, 429, "good"], "beta-chat": [429]}
        result = self.run_test()
        self.assertEqual([(e["answered"], e.get("why")) for e in result["requests"]],
                         [(True, None), (False, "HTTP 429"), (True, None)])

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
                        {"links": []}, {"links": links + ["http://{host1}/same-every-day"]},
                        {"links": links + ["http://{host1}/{token}/{token}"]}, {"links": links + ["http://{host2}/{token}"]},
                        {"hosts": []}, {"links": links + [self.base + "/{token}"]}):  # a host would be published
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
            self.assertEqual(fingerprinted(), {"a-chat": "chat", "a-decision": "decision"})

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


class Settings(Case):
    """What becomes of the settings when new ones replace them."""

    def test_the_published_file_is_the_one_every_result_signed_and_gives_no_address_away(self):
        result = self.run_test()
        self.replace(5)
        digest, settings, first, last = pt.published()[0]
        self.assertEqual((digest, first, last), (result["settings_sha256"], 3, 5))
        with open(os.path.join(self.folder, "runs-3-to-5.json"), encoding="utf-8") as handle:
            said = handle.read()
        for secret in (self.host, "the-list", "skipme", *pt.HIDDEN):
            self.assertNotIn(secret, said.replace("hidden_sha256", ""))
        self.assertEqual(set(settings), set(self.settings) - set(pt.HIDDEN) | {"hidden_sha256"})
        for public in ("ab" * 32, "Secret wording: see {link}", "http://{host1}/files/{token}"):
            self.assertIn(public, said)

    def test_the_signed_name_of_the_settings_changes_with_anything_in_them(self):
        names = {pt.settings_sha256(self.settings)}
        for name, value in self.settings.items():
            changed = {"hosts": ["x"], "hosts_before": {"1": ["y"]}}.get(name) or (
                value + 1 if isinstance(value, int) else value + type(value)("x") if not isinstance(value, dict) else {})
            names.add(pt.settings_sha256(dict(self.settings, **{name: changed})))
        self.assertEqual(len(names), 1 + len(self.settings))
        self.assertEqual({pt.settings_sha256(json.loads(json.dumps(self.settings)))}, {pt.settings_sha256(self.settings)})

    def test_every_request_of_a_run_can_be_made_again_once_its_settings_are_published(self):
        sent = {}
        result = self.run_test()
        for _, name, body, _ in self.world.asked:
            sent[name] = json.loads(body.decode().replace(self.host, "{host1}"))
        path = saved(result)
        code, said = self.command("requests", path, "--run", "5")
        self.assertEqual((code, said), (1, "The settings of run 5 are not published in %s/." % self.folder))
        self.replace(5)
        code, said = self.command("requests", path, "--run", "5")
        head, *bodies = said.split("\nrequest ")
        self.assertEqual((code, head), (0, "Run 5, attempt 1, of %s. Its links and texts are the ones the signed result "
                                           "names.\n" % result["date"]))
        self.assertEqual([body.split("\n", 1)[0] for body in bodies],
                         ["1, POST /v1/decisions", "2, POST /v1/chat/completions", "3, POST /v1/chat/completions"])
        self.assertEqual([json.loads(body.split("\n", 1)[1]) for body in bodies], [sent[name] for name in COVERED])
        self.assertEqual(self.command("requests", path, "--run", "4"), (1, "There is no result of run 4 in %s.\n" % path))

    def test_a_request_is_printed_as_utf_8_wherever_the_output_goes(self):
        text = "\u6771\u4eac \u2192 Z\u00fcrich {link}"
        self.settings["requests"]["chat"] = [{"messages": [{"role": "user", "content": text}], "max_tokens": 9}]
        path = saved(self.run_test())
        self.replace(5)
        with mock.patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252")) as out:
            self.assertEqual(pt.main(["requests", path, "--run", "5"]), 0)
            out.flush()
            said = out.buffer.getvalue().decode("utf-8")
        self.assertIn(text.replace("{link}", "http://{host1}/files/"), said)

    def test_requests_are_never_made_from_a_file_that_is_not_the_one_that_was_signed(self):
        result = self.run_test()
        self.replace(5)
        path = os.path.join(self.folder, "runs-3-to-5.json")
        with open(path, encoding="utf-8") as handle:
            said = handle.read()
        for changed in (said.replace("Secret wording: see", "Ordinary wording: see"), said.replace("128", "129"), said + " "):
            self.assertNotEqual(changed, said)
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(changed)
            code, out = self.command("requests", saved(result), "--run", "5")
            self.assertEqual((code, out), (1, "The settings of run 5 are not published in %s/." % self.folder))
            self.assertEqual(self.reported(result, dict(result, run=6, settings_sha256="1" * 64))[0],
                             "  its links and texts were replaced and are NOT in %s/" % self.folder)
        # The runs before run 5 signed their links alone in a form that can be compared.
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(said)
        for run, links, code in ((4, pt.links_sha256(json.loads(said)), 0), (4, "0" * 64, 1),
                                 (5, pt.links_sha256(json.loads(said)), 1)):
            early = dict(result, run=run, settings_sha256="0" * 64, links_sha256=links)
            done = self.command("requests", saved(early), "--run", str(run))
            self.assertEqual((done[0], "Its links are the ones" in done[1]), (code, not code))

    def test_links_sent_with_earlier_settings_stay_looked_for_and_their_addresses_tested(self):
        self.world.opened.append(pt.token(self.settings, 4, 1, 2))
        first = self.replace(4)
        self.world.opened += [pt.token(self.settings, 6, 2, 1), pt.token(first, 5, 1, 1), pt.token(self.settings, 7, 1, 1)]
        second = self.replace(6, key="ef" * 32, links=["http://{host1}/newer/{token}"])   # the last two were never sent
        self.world.opened.append(pt.token(self.settings, 7, 1, 3))
        result = self.run_test(run=8)
        self.assertEqual((result["links_since_run"], result["links_opened"], result["own_links_recorded"]), (3, 3, True))
        self.assertEqual(result["opened"], [{"run": 4, "attempt": 1, "request": 2}, {"run": 6, "attempt": 2, "request": 1},
                                            {"run": 7, "attempt": 1, "request": 3}])
        own = [link for made in (self.settings, second, first) for link in pt.own_links(made, 8, 1).values()]
        self.assertEqual(self.world.opened[5:], [link.rsplit("/", 1)[1] for link in own])
        self.world.records = "/new"   # the first addresses no longer record
        self.assertFalse(self.run_test(run=9)["own_links_recorded"])

    def test_a_link_that_others_could_make_when_it_was_first_opened_is_only_counted(self):
        sent = [pt.token(self.settings, 4, 1, place) for place in (1, 2, 3)]
        self.world.opened.append(sent[0])
        self.replace(4)
        self.assertEqual(self.run_test(run=5)["opened_late"], 0)
        self.world.opened += [sent[1], sent[0], sent[2], pt.token(self.settings, 5, 1, 1)]
        result = self.run_test(run=6)
        self.assertEqual((result["links_opened"], result["opened"], result["opened_late"]), (
            2, [{"run": 4, "attempt": 1, "request": 1}, {"run": 5, "attempt": 1, "request": 1}], 2))
        line = "  links first opened after their settings were replaced, when others could make them too: 2"
        self.assertIn(line, pt.described(result))
        self.assertEqual([one for one in pt.described(dict(result, opened_late=0)) if "others could" in one], [])

    def test_a_run_says_only_what_it_looked_for(self):
        self.world.opened.append(pt.token(self.settings, 4, 1, 2))
        old = self.replace(4, publish=False)
        self.assertEqual([self.run_test(run=6)[name] for name in ("links_since_run", "links_opened")], [5, 0])
        with open(os.path.join(self.folder, "runs-3-to-3.json"), "wb") as handle:   # run 4 is missing
            handle.write(pt.shown(old))
        self.assertEqual(self.run_test(run=6)["links_since_run"], 5)
        os.rename(os.path.join(self.folder, "runs-3-to-3.json"), os.path.join(self.folder, "runs-3-to-4.json"))
        self.assertEqual([self.run_test(run=6)[name] for name in ("links_since_run", "links_opened")], [3, 1])
        self.settings["hosts_before"] = {}   # nothing shows that the old addresses still record
        self.assertEqual([self.run_test(run=6)[name] for name in ("links_since_run", "links_opened")], [5, 0])

    def test_a_run_never_uses_settings_that_are_published(self):
        old = self.replace(4)
        self.assertEqual(self.run_test(run=5)["links_opened"], 0)
        sent, new = (len(self.world.asked), len(self.world.opened)), self.settings
        for self.settings in (dict(old, since_run=5), dict(old, since_run=5, words={}, hosts=["127.0.0.1:1"]),
                              dict(new, key=old["key"]), dict(new, requests=old["requests"])):
            with self.assertRaises(ValueError):
                self.run_test(run=5)
        self.assertEqual((len(self.world.asked), len(self.world.opened)), sent)

    def reported(self, *results):
        said = [verified(result, "2026-12-%dT12:00:00Z" % (20 + result["run"]), result["run"], "a") for result in results]
        with mock.patch.object(pt.DAILY, "changed_since", lambda commit: []):
            out = self.command("report", saved(said))[1].splitlines()
        return [line for line in out if line.startswith(("  its ", "  CHANGED", "links and "))]

    def test_the_report_follows_what_became_of_the_settings(self):
        published = "  its links and texts are published: %s/runs-%s.json"
        in_use = "links and texts still in use, published when new ones replace them: those since run %d"
        three, four = self.run_test(run=3), self.run_test(run=4)
        self.assertEqual(self.reported(three, four), [in_use % 3])
        self.replace(4)
        self.assertEqual(self.reported(three, four), [published % (self.folder, "3-to-4")] * 2)   # no run used new ones yet
        five = self.run_test(run=5)
        self.assertEqual(self.reported(three, four, five), [published % (self.folder, "3-to-4")] * 2 + [in_use % 5])
        first = dict(three, settings_sha256="0" * 64, links_sha256=pt.links_sha256(pt.published()[0][1]))
        self.assertEqual(self.reported(first, five)[0], "  its links are published: %s/runs-3-to-4.json" % self.folder)
        os.remove(os.path.join(self.folder, "runs-3-to-4.json"))
        gone = "  its links and texts were replaced and are NOT in %s/" % self.folder
        unpublished = "  CHANGED: the settings of the runs before this one were replaced and are not published"
        lost = "  CHANGED: links that runs before this one sent are no longer looked for"
        self.assertEqual(self.reported(three, four, five), [gone, gone, unpublished, in_use % 5])
        self.replace(5, publish=False, key="ef" * 32)
        six = self.run_test(run=6)
        self.assertEqual(self.reported(five, six), [gone, unpublished, lost, in_use % 6])
        self.assertEqual(self.reported(five, dict(six, settings_sha256=five["settings_sha256"])), [lost, in_use % 5])
        self.assertEqual(self.reported(five, dict(five, run=6)), [in_use % 5])

    def test_an_opened_link_that_a_later_result_leaves_out_is_named(self):
        one, two = {"run": 3, "attempt": 1, "request": 2}, {"run": 4, "attempt": 2, "request": 1}
        three = self.run_test(run=3)
        results = [dict(three, run=run, opened=opened, links_opened=count) for run, opened, count in (
            (3, [one], 1), (4, [one, two], 2), (5, [], None), (6, [two], 1), (7, [], 0), (8, [one, two], 2))]
        said = "  CHANGED: an earlier result names request %d of run %d, attempt %d as opened, and this one does not"
        first, second = said % (2, 3, 1), said % (1, 4, 2)
        self.assertEqual(self.reported(*results)[:-1], [first, first, second])   # 5 could not read the record and says so
        self.assertEqual([pt.left_out(result, results[:place]) for place, result in enumerate(results)],
                         [[], [], [], [first], [first, second], []])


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
        self.assertEqual(json.loads(written)["settings_sha256"], hashlib.sha256(pt.shown(self.settings)).hexdigest())
        self.assertEqual(written.count("\n"), 0)  # one line, as the workflow hands it on
        tokens = [pt.token(self.settings, 5, 1, place) for place in range(-1, 4)]
        for secret in self.secrets() + tokens:
            self.assertNotIn(secret, said + written)

    def test_a_run_that_breaks_prints_nothing_secret(self):
        said = ""
        for broken in ({"links": ["not a link {token}"]}, {"links": []}, {"requests": {}}, {"letters": ""}, {"key": None},
                       {"hosts": []}):
            with mock.patch.dict(self.settings, broken):  # urllib names the whole link in its error
                code, more, written = self.run_to_file()
            self.assertEqual((code, written), (1, None))
            said += more
        for text in ("no settings", "", base64.b64encode(b"x").decode()):
            code, more, written = self.run_to_file(PRIVACY_TEST_SETTINGS=text)
            self.assertEqual((code, written), (1, None))
            said += more
        with mock.patch.object(pt, "run_test", side_effect=ValueError("unknown url type: %s" % self.host)):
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

    def report(self, said, *requirement):
        return self.command("report", saved(said), *requirement)

    def test_the_report_and_what_it_requires(self):
        good = dict(self.run_test(), not_tested=[])

        def met(**changes):
            result = dict(good, **changes)
            return [name for name in sorted(pt.REQUIREMENTS) if self.report(result, "--require", name)[0] == 0]

        code, said = self.report(good)
        self.assertEqual(code, 0)
        self.assertIn("test links opened since run 3: 0", said)
        self.assertIn("alpha-decision, beta-chat, gamma-chat", said)
        self.assertEqual(met(), ["all-tested", "none-newly-opened", "record-works"])
        opened = {"links_opened": 1, "opened": [{"run": 4, "attempt": 1, "request": 2}]}
        self.assertEqual(met(**opened), ["all-tested", "record-works"])
        self.assertEqual(met(links_opened=None), ["all-tested", "none-newly-opened"])
        self.assertEqual(met(own_links_recorded=False), ["all-tested", "none-newly-opened"])
        self.assertEqual(met(not_tested=["a-chat"]), ["none-newly-opened", "record-works"])
        self.assertEqual(met(requests=[]), ["none-newly-opened", "record-works"])
        self.assertEqual(met(requests=good["requests"][1:] + [dict(good["requests"][0], receipt="not valid")]),
                         ["none-newly-opened", "record-works"])

    def test_an_opened_link_stays_in_the_report_and_counts_as_new_until_it_is_explained(self):
        path, link = os.path.join(self.folder, "opened.json"), {"run": 4, "attempt": 1, "request": 2}
        result = dict(self.run_test(), links_opened=2, opened=[link, dict(link, run=5)])
        for known in ([], [dict(link, known="Opened by a tester.")], [dict(link, known="Opened by a tester."),
                                                                      dict(link, run=5, known="Not known who.")]):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(known, handle)
            with mock.patch.object(pt, "EXPLAINED", path):
                said = self.report(result)[1].splitlines()
                self.assertEqual(self.report(result, "--require", "none-newly-opened")[0], 0 if len(known) == 2 else 1)
            self.assertEqual([said[0].split(": ")[-1], *said[1:3]], [
                "2", "  opened: request 2 of run 4, attempt 1: " + (known[0]["known"] if known else "NEW, not explained yet"),
                "  opened: request 2 of run 5, attempt 1: " + ("Not known who." if len(known) == 2
                                                               else "NEW, not explained yet")])

    def test_the_report_reads_what_github_prints(self):
        result = self.run_test()
        said = [verified(result, "2027-01-02T09:00:00Z", 7, "b"), verified(result, "2026-12-30T12:00:00Z", 5, "a")]
        with mock.patch.object(pt.DAILY, "changed_since", {"a": [], "b": ["check_receipt.py"]}.get), \
                mock.patch.object(pt.DAILY, "days_without", lambda results: ["2026-12-31"]):
            code, out = self.report(said)
        self.assertEqual((code, [line for line in out.splitlines() if "tested" not in line]), (0, [
            "2026-12-30, run 5: test links opened since run 3: 0", "  commit a, the same code as here", "  https://run/5",
            "2027-01-02, run 7: test links opened since run 3: 0", "  commit b, NOT the same code as here: check_receipt.py",
            "  https://run/7", "days without a result: 2026-12-31",
            "runs without a result here: none (Sigstore's public log has 0 of the 2 above)",
            "links and texts still in use, published when new ones replace them: those since run 5"]))
        self.assertEqual([self.report(said, "--require", name)[0] for name in ("none-newly-opened", "all-tested")], [0, 1])

    def test_no_result_is_no_good_result(self):
        for requirement in ((), ("--require", "none-newly-opened")):
            code, out = self.report([], *requirement)
            self.assertEqual((code, out.split(":")[0]), (1, "days without a result"))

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


if __name__ == "__main__":
    unittest.main()
