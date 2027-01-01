"""Offline tests of daily_check.py, against a local server that stands in for the API and for Hugging Face. Run with:
python -m unittest discover -s tests"""
import base64
import contextlib
import http.server
import io
import json
import lzma
import os
import random
import re
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_model  # noqa: E402
import check_receipt as rc  # noqa: E402
import daily_check as dc  # noqa: E402
import make_fingerprint  # noqa: E402
import signed_runs as sr  # noqa: E402
from test_check_receipt import KEYS, Signer, receipt_for  # noqa: E402
from test_check_statement import FACTS, signed  # noqa: E402
from test_signed_runs import saved, verified  # noqa: E402

REAL = dc.fingerprints   # each test puts others in its place
FILES = {"model-1.safetensors": "1" * 64, "model-2.safetensors": "2" * 64}
# What check_answer.py says of a model's texts when they are its own.
TOLD = {"result": "matches", "tokens": 1400, "choices": 700, "average": 0.01, "chance": 0.05, "limit": 0.15, "foreign": 0.001,
        "foreign_limit": 0.02, "numbers": 300, "off": 0.036, "off_chance": 0.005, "off_limit": 0.045, "left_out": []}


def fingerprint(model, kind="chat-first-token", mirror=False):
    said = {"model": model, "kind": kind, "weights": "maker/" + model, "revision": "a" * 40, "weight_files_sha256": FILES,
            "limits": {"average_gap": 0.3, "first_token": 0.6, "probability_gap": 0.045}}
    if mirror:
        said["mirror"] = {"repo": "empiriolabsai/" + model, "revision": "b" * 40}
    return said


def listed(one, **changes):
    entry = {"id": one["model"], "native_inference": True, "hugging_face_id": one["weights"],
             "hugging_face_revision": one["revision"]}
    if "mirror" in one:
        entry.update(hugging_face_mirror_id=one["mirror"]["repo"], hugging_face_mirror_revision=one["mirror"]["revision"])
    return dict(entry, **changes)


def held(revision, files=FILES):
    """What Hugging Face answers for one revision."""
    return {"sha": revision, "siblings": [{"rfilename": "config.json", "size": 5}] + [
        {"rfilename": name, "size": 9, "lfs": {"sha256": digest, "size": 9}} for name, digest in files.items()]}


def statement(hours):
    """EmpirioLabs' statement of its own checks, signed that long ago."""
    return signed(dict(FACTS, issued_at=int(time.time() - hours * 3600)))


class Server(http.server.BaseHTTPRequestHandler):
    """Answers a path with what `answers` holds for it: JSON, or a status."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.server.asked.append(self.path)
        said = self.server.answers.get(self.path, 404)
        if isinstance(said, list) and said and isinstance(said[0], int):
            said = said.pop(0) if len(said) > 1 else said[0]
        status, body = (said, b"") if isinstance(said, int) else (200, said if isinstance(said, bytes) else json.dumps(said).encode())
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Case(unittest.TestCase):
    MODELS = (("a-chat", "chat-first-token", True), ("a-decision", "decision", False), ("a-picture", "image", False))

    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.asked = self.asked = []
        self.fingerprints = [fingerprint(*one) for one in self.MODELS]
        self.server.answers = self.answers = {
            "/v1/models": {"data": [listed(one) for one in self.fingerprints] + [{"id": "someone-elses", "native_inference": False}]},
            "/v1/receipts/keys": {"keys": KEYS}, "/v1/verification": statement(hours=1)}
        for one in self.fingerprints:
            self.answers[self.at(one["weights"], "a" * 40)] = held("a" * 40)
        self.answers[self.at("empiriolabsai/a-chat", "b" * 40)] = held("b" * 40)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        base = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.sleep, self.says = mock.Mock(), {}   # what check_model.py says of a model, try by try (a match when not named)
        for patch in (mock.patch.object(rc, "API", base + "/v1"), mock.patch.object(dc, "HUB", base + "/hub/%s/%s"),
                      mock.patch.object(dc.time, "sleep", self.sleep), mock.patch.object(sr, "_ask_log", lambda *_: []),
                      mock.patch.object(rc, "load_keys", lambda source="pinned": KEYS),
                      mock.patch.object(dc, "fingerprints", lambda: [(one["model"] + ".json", one) for one in self.fingerprints]),
                      mock.patch.object(make_fingerprint, "made_again_here", lambda: [
                          one["model"] for one in self.fingerprints if one["kind"] == "chat-first-token"]),
                      mock.patch.object(check_model, "check_one", self.check_one),
                      mock.patch.object(check_model, "Asker", self.asker), mock.patch.object(rc, "post", self.post)):
            patch.start()
            self.addCleanup(patch.stop)
        self.checked, self.askers, self.read, self.posted = [], [], {}, []
        self.failures = {}                        # how often each model fails before it answers a question
        self.not_again = set()                    # the fingerprints that GitHub has not signed as made again
        self.signed_for = lambda model: model     # what the receipts name, None for none that is valid
        self.text_signed_for = None               # what those of the longer texts name, where that is something else
        self.shown = lambda top: top              # what a live model shows of its list

    @staticmethod
    def at(repository, revision):
        return "/hub/%s/%s" % (repository, revision)

    def check_one(self, model, path, key, keys):
        self.checked.append((model, path, key, keys))
        said = self.says.get(model, [0])
        code = said.pop(0) if len(said) > 1 else said[0]
        if isinstance(code, BaseException):
            raise code
        print("%s says %d\n  a second line" % (model, code))
        return code

    def asker(self, model, ours, key, keys):
        """Stands in for check_model.Asker: 20 likely tokens for every question, the prompt's length and a receipt."""
        one, asked = mock.Mock(receipts=[]), self.read.setdefault(model, [])
        self.askers.append((model, ours, key, keys))

        def read(question):
            if self.failures.get(model):
                self.failures[model] -= 1
                raise OSError("sk-secret")
            asked.append(question)
            name = self.signed_for(model)
            one.receipts.append((True, {"model": name}) if name else (False, "the signature is not valid"))
            return self.shown([["%s %d" % (model, n), -0.51234 - n] for n in range(20)]), len(question)
        one.read = read
        return one

    def post(self, path, body, key):
        """What the API answers to a request for a text: the bytes sent and received."""
        self.posted.append((path, body, key))
        name = (self.text_signed_for or self.signed_for)(body["model"])
        request, answer = json.dumps(body).encode(), json.dumps({"choices": [{"message": {"role": "assistant", "content": "\u00fcnd so."}}]}).encode()
        receipt = receipt_for(request, answer, model=name or body["model"])
        if not name:
            receipt["served_by"] = "somebody-else"
        return request, answer[:-1] + b',"receipt":' + json.dumps(receipt).encode() + b"}"

    def ran(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return dc.run_check(7, 1, "sk-secret", KEYS)

    def run_check(self, change=lambda said: None):
        """A run's whole result: what `run` finds, with every live model's own numbers as those of its public weights, once
        `change` had them."""
        result = self.ran()
        said = self.worked_out(result)
        change(said)
        return self.add(result, said)

    @staticmethod
    def worked_out(result):
        """{model: what the server that worked it out hands back}, where every model is the public one."""
        models = dc.unpacked(result["new"]["asked"])["models"]
        return dict((model, {"model": model, "rows": said["rows"], "texts": TOLD}) for model, said in models.items() if said)

    def add(self, result, said):
        """The whole result, with what each server handed back (an object, or the text itself)."""
        packed = [one if isinstance(one, str) else json.dumps(base64.b64encode(lzma.compress(json.dumps(one).encode())).decode())
                  for one in said.values()]
        paths = [os.path.join(tempfile.mkdtemp(), name) for name in ("result.json", "worked-out.json", "made-again.txt", "whole.json")]
        for path, one in zip(paths, (result, dict(("new%d" % n, one) for n, one in enumerate(packed)))):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(one, handle)
        with open(paths[2], "w", encoding="utf-8") as handle:
            handle.write("".join(one["model"] + "\n" for one in self.fingerprints if one["model"] not in self.not_again))
        self.assertEqual(self.command("add", "--result", paths[0], "--worked-out", paths[1], "--made-again", paths[2], "--to", paths[3])[0], 0)
        with open(paths[3], encoding="utf-8") as handle:
            return json.load(handle)

    def met(self, result):
        return [name for name in sorted(dc.REQUIREMENTS) if self.command("report", saved(result), "--require", name)[0] == 0]

    def command(self, *argv, **environment):
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(out):
            code = dc.main(list(argv))
        return code, out.getvalue()


EVERY = ["keys-same", "made-again", "models-match", "new-no-mismatch", "new-worked-out", "statement-signed", "weights-public"]


class Models(Case):
    def test_every_chat_and_decision_model_is_checked_and_nothing_is_checked_twice_that_matches(self):
        result = self.run_check()
        self.assertEqual(self.checked, [(name, name + ".json", "sk-secret", KEYS) for name in ("a-chat", "a-decision")])
        self.assertEqual(result["models"], [{"model": name, "matches": True, "tries": [[name + " says 0", "  a second line"]]}
                                            for name in ("a-chat", "a-decision")])
        self.assertEqual((self.met(result), self.sleep.called), (EVERY, False))

    def test_a_model_that_does_not_match_is_checked_again_and_every_try_is_kept(self):
        self.says = {"a-chat": [1, ValueError("sk-secret"), 0], "a-decision": [0]}
        result = self.run_check()
        self.assertEqual([one[0] for one in self.checked], ["a-chat", "a-decision", "a-chat", "a-chat"])
        self.assertEqual(result["models"][0], {"model": "a-chat", "matches": True, "tries": [
            ["a-chat says 1", "  a second line"], ["a-chat could not be checked: ValueError"], ["a-chat says 0", "  a second line"]]})
        self.assertEqual([call.args for call in self.sleep.call_args_list], [(dc.WAIT,)] * 2)
        for codes in ([1], [2], [OSError()], [1, 2, 1, 0]):   # a fourth try would match
            self.says = {"a-decision": codes}
            result = self.run_check()
            self.assertEqual([(entry["matches"], len(entry["tries"])) for entry in result["models"]], [(True, 1), (False, 3)])
            self.assertEqual(self.met(result), [name for name in EVERY if name != "models-match"])
        said = self.command("report", saved(result))[1].splitlines()
        self.assertTrue(said[0].endswith("run 7: 1 of 2 chat and decision models match with every answer signed"))
        self.assertEqual(said[1:5], ["  matching: a-chat", "  NOT MATCHING in 3 tries, the last one:", "    a-decision says 1",
                                     "      a second line"])

    def test_the_report_says_when_a_model_matched_only_on_a_later_try(self):
        self.says = {"a-chat": [2, 1, 0]}
        said = self.command("report", saved(self.run_check()))[1].splitlines()
        self.assertEqual(said[1:4], ["  matching: a-chat, a-decision", "  matching only on try 3, the try before it:",
                                     "    a-chat says 1"])

    def test_the_models_checked_are_those_of_the_fingerprints_here(self):
        with mock.patch.object(dc, "fingerprints", REAL), contextlib.redirect_stdout(io.StringIO()):
            entries = dc.check_models("k", KEYS)
        kinds = dict((one["model"], one["kind"]) for _, one in REAL())
        self.assertEqual([entry["model"] for entry in entries], [name for name in sorted(kinds) if kinds[name] in dc.KINDS])
        self.assertGreaterEqual(len(entries), 9)


class NewQuestions(Case):
    MODELS = Case.MODELS + (("b-chat", "chat-first-token", False), ("c-chat", "chat-first-token", False))
    CHAT = ["a-chat", "b-chat", "c-chat"]
    HEAD = "  new questions: 50, made up in this run. What each model answered, against its public weights:"
    LINE = "    %s: %s, the same most likely first token on 50 of 50 (needs 30), average gap %.3f (limit 0.30), every answer signed"
    TEXTS = "      its longer texts: %s, a choice at 700 of 1400 tokens, average gap 0.010, chance up to 0.050 (limit 0.15), " \
            "foreign tokens 0.1%% more than chance allows (limit 2%%), " \
            "the API's own probabilities 3.6 points away at 300 of these tokens, chance up to 0.5 (limit 4.5)"
    NONE = "    the answers of each fit the public weights of none of the others"

    def without(self, *missing):
        return [name for name in EVERY if name not in missing]

    def report(self, result):
        """The lines about the new questions."""
        lines = self.command("report", saved(result))[1].splitlines()
        return [line for line in lines if line.startswith(("  new questions", "    "))]

    def test_every_chat_model_gets_the_same_questions_and_requests_and_every_one_is_worked_out(self):
        result = self.run_check()
        asked = dc.unpacked(result["new"]["asked"])
        self.assertEqual(self.askers, [(one["model"], one, "sk-secret", KEYS) for one in self.fingerprints if "chat" in one["model"]])
        questions = asked["questions"]
        self.assertEqual((len(set(questions)), len(questions), self.read), (50, 50, dict.fromkeys(self.CHAT, questions)))
        bodies = [body for _, body, _ in self.posted]
        for number, model in enumerate(self.CHAT):   # five longer texts, the same requests to each model
            mine = bodies[5 * number:5 * number + 5]
            self.assertEqual([dict(body, model="any") for body in mine], [dict(body, model="any") for body in bodies[:5]])
            self.assertEqual([body["model"] for body in mine], [model] * 5)
            self.assertEqual([one for one in asked["models"][model]["texts"]], [[part.decode() for part in self.post("", body, "")] for body in mine])
        self.assertEqual({(path, key) for path, _, key in self.posted[:15]}, {("/chat/completions", "sk-secret")})
        for body, (form, options) in zip(bodies, dc.TEXTS):
            self.assertEqual({name: body[name] for name in body if name not in ("model", "messages")}, options)
            self.assertEqual([one["role"] for one in body["messages"]], ["system", "user"])
            self.assertRegex(body["messages"][1]["content"], "[^{}]*".join(re.escape(part).replace(r"\ a\ ", r"\ an?\ ") for part in re.split(r"\{\w+\}", form)) + "$")
        self.assertEqual((list(result["new"]["found"]), self.met(result)), (self.CHAT, EVERY))
        self.assertEqual(self.report(result), [self.HEAD] + [
            line for model in self.CHAT for line in (self.LINE % (model, "matches", 0), self.TEXTS % "matches")] + [self.NONE])
        self.assertEqual(set(questions) & set(dc.unpacked(self.ran()["new"]["asked"])["questions"]), set())

    def test_the_server_that_works_a_model_out_is_not_told_what_the_live_one_answered(self):
        asked = dc.unpacked(self.ran()["new"]["asked"])
        told = dc.for_one(asked, "b-chat")
        self.assertEqual(told, {"model": "b-chat", "day": sr.utc_today().isoformat(), "questions": asked["questions"],
                                "texts": asked["models"]["b-chat"]["texts"]})
        self.assertIn("-0.512, -1.512", json.dumps(asked["models"]["b-chat"]["rows"]))
        self.assertNotIn("0.512", json.dumps(told))

    def test_other_answers_other_texts_or_an_unsigned_one_are_a_mismatch_of_their_own(self):
        def rows(change):
            return lambda said: said["b-chat"].update(rows=[change(*row) for row in said["b-chat"]["rows"]])
        for change, gap in ((lambda length, tokens, values: [length, tokens, [value - 0.4 for value in values]], 0.4),
                            (lambda length, tokens, values: [length, ["x" + token for token in tokens], values], check_model.MOST),
                            (lambda length, tokens, values: [length + 1, tokens, values], 0)):   # one token more than was sent
            result = self.run_check(rows(change))
            self.assertEqual(self.met(result), self.without("new-no-mismatch"))
            self.assertAlmostEqual(result["new"]["found"]["b-chat"]["average_gap"], gap)
            self.assertIn("    b-chat: DOES NOT MATCH, the same most likely first token on ", self.report(result)[3])
            self.assertEqual(self.report(result)[1:7:2], [self.LINE % ("a-chat", "matches", 0), self.report(result)[3], self.LINE % ("c-chat", "matches", 0)])
        result = self.run_check(rows(lambda length, tokens, values: [length, tokens, values[:1] + [0.0] + values[2:]]))
        self.assertIn("    b-chat: DOES NOT MATCH, the same most likely first token on 0 of 50", self.report(result)[3])
        result = self.run_check(lambda said: said["c-chat"].update(texts=dict(TOLD, result="DOES NOT MATCH")))
        self.assertEqual((self.met(result), self.report(result)[-2]), (self.without("new-no-mismatch"), self.TEXTS % "DOES NOT MATCH"))
        own = lambda model: model
        for wrong in (lambda model: "another-model", lambda model: None):   # on the answers to the questions alone, and on the texts alone
            for self.signed_for, self.text_signed_for in ((wrong, own), (own, wrong)):
                result = self.run_check()
                self.assertEqual(self.met(result), self.without("new-no-mismatch"))
                self.assertTrue(self.report(result)[1].endswith("(limit 0.30), NOT every answer signed"))
        self.signed_for = self.text_signed_for = own
        result = self.ran()
        asked = dc.unpacked(result["new"]["asked"])
        text = asked["models"]["a-chat"]["texts"][3]
        text[1] = text[1].replace("nd so", "nd no")   # not what was signed
        result["new"]["asked"] = dc.packed(asked)
        self.assertEqual(self.met(self.add(result, self.worked_out(result))), self.without("new-no-mismatch"))

    def test_nothing_but_the_answers_to_the_questions_asked_is_taken_from_the_server_that_works_them_out(self):
        result = self.ran()
        good = self.worked_out(result)
        rows = good["b-chat"]["rows"]

        def other(row):
            return {"rows": [row] + rows[1:]}
        length, tokens, values = rows[0]
        for made in ("", "{", "[]", "null", "{}", '""', '"x"', json.dumps(dc.packed([])), {"rows": 3}, {"rows": []}, {"rows": rows[1:]},
                     {"rows": rows + rows[:1]}, {"rows": ["x"] * 50}, {"texts": None}, {"texts": {"result": "matches"}},
                     {"texts": dict(TOLD, average="x")}, {"texts": dict(TOLD, foreign=float("nan"))}, {"texts": dict(TOLD, left_out=None)},
                     {"texts": dict(TOLD, off="x")}, {"texts": dict(TOLD, off=float("inf"))}, {"texts": dict(TOLD, numbers=None)},
                     {"model": "a-decision"}, {"model": "x"}, {"model": None},
                     other([length, tokens[:19], values[:19]]), other([length, tokens * 2, values * 2]), other([length, tokens, values[:19]]),
                     other([length, tokens, ["b"] * 20]), other([None, tokens, values]), other([length, tokens]),
                     other([length, tokens, [float("nan")] * 20]), other([length, tokens, [float("-inf")] * 20])):
            whole = self.add(result, dict(good, **{"b-chat": made if isinstance(made, str) else dict(good["b-chat"], **made)}))
            self.assertEqual(list(whole["new"]["found"]), ["a-chat", "c-chat"])
            self.assertEqual(self.met(whole), self.without("new-worked-out"))
            self.assertEqual(self.report(whole)[:2], ["  new questions: NOT WORKED OUT for b-chat", self.HEAD])
        whole = self.add(result, good)
        self.assertEqual(self.add(result, dict((model, dict(said, limits={"average_gap": 99}, signed=True, texts=dict(TOLD, more=1)))
                                               for model, said in good.items())), whole)
        self.assertEqual(dict(whole, new=dict(whole["new"], found={}), made_again=None), dict(result, made_again=None))
        with mock.patch.object(dc, "unpacked", side_effect=lambda text: self.fail("too much")), self.assertRaises(AssertionError):
            self.add(result, good)
        self.assertRaises(ValueError, dc.unpacked, base64.b64encode(lzma.compress(b" " * (1 << 24) + b"1")).decode())

    def test_a_model_that_does_not_answer_or_is_not_worked_out_does_not_stop_the_others(self):
        self.failures = {"b-chat": 2, "c-chat": 3}   # asked three times at most
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            asked = dc.ask_all_anew("sk-secret", KEYS)
        self.assertEqual((asked["day"], [one for one in self.CHAT if asked["models"][one]]), (sr.utc_today().isoformat(), ["a-chat", "b-chat"]))
        self.assertEqual(printed.getvalue(), "c-chat did not answer the new questions: OSError\n")
        self.failures, self.shown = {}, lambda top: [[token, float("nan") if token[0] == "b" else value] for token, value in top]
        with contextlib.redirect_stdout(io.StringIO()):   # what is no number is no answer
            asked = dc.ask_all_anew("sk-secret", KEYS)
        self.assertEqual([one for one in self.CHAT if asked["models"][one]], ["a-chat", "c-chat"])
        self.shown = lambda top: top
        self.failures = {"c-chat": 99}
        result = self.run_check(lambda said: said.pop("a-chat"))
        self.assertEqual((self.met(result), self.report(result)), (self.without("new-worked-out"), [
            "  new questions: NOT WORKED OUT for a-chat", "  new questions: NOT ANSWERED by c-chat", self.HEAD,
            self.LINE % ("b-chat", "matches", 0), self.TEXTS % "matches"]))   # and nothing of others, with only one worked out
        self.failures = dict.fromkeys(self.CHAT, 99)
        result = self.run_check()
        self.assertEqual((result["new"]["found"], self.met(result)), ({}, self.without("new-worked-out")))
        self.assertEqual(self.report(result)[-1], "  new questions: none were asked and worked out")

    def test_an_answer_that_fits_the_public_weights_of_another_model_too_is_a_mismatch(self):
        self.shown = lambda top: [["any model %s" % token.split()[1], value] for token, value in top]
        result = self.run_check()   # every model gives the same answers here
        self.assertEqual([result["new"]["found"][model]["others"] for model in self.CHAT], [
            ["b-chat", "c-chat"], ["a-chat", "c-chat"], ["a-chat", "b-chat"]])
        self.assertEqual(self.met(result), self.without("new-no-mismatch"))
        lines = self.report(result)
        self.assertEqual((lines[1:5], self.NONE in lines), ([self.LINE % ("a-chat", "matches", 0), self.TEXTS % "matches",
            "      ITS ANSWERS FIT THE PUBLIC WEIGHTS OF b-chat TOO", "      ITS ANSWERS FIT THE PUBLIC WEIGHTS OF c-chat TOO"], False))
        # By the limits of the other, not by its own.
        self.shown = lambda top: [["any model %s" % token.split()[1], value - 0.4 * (top[0][0][0] == "b")] for token, value in top]
        self.fingerprints[0]["limits"] = {"average_gap": 0.5, "first_token": 0.6}
        found = self.run_check()["new"]["found"]
        self.assertEqual([found[model]["others"] for model in self.CHAT], [["c-chat"], ["a-chat"], ["a-chat"]])
        # Answers that every model would give do not tell it from the others either.
        self.shown = lambda top: [["any model %d" % n, -0.001 if n == 0 else -9.0 - n] for n in range(20)]
        result = self.run_check()
        self.assertEqual([(one["result"], len(one["others"])) for one in result["new"]["found"].values()], [("CANNOT TELL", 2)] * 3)
        self.assertEqual(self.met(result), self.without("new-no-mismatch", "new-worked-out"))

    def test_two_texts_ask_for_the_apis_own_probabilities_where_the_fingerprint_has_a_limit_for_them(self):
        self.assertEqual([options.get("logprobs") for _, options in dc.TEXTS], [True, None, None, True, None])
        self.assertEqual([options["temperature"] for _, options in dc.TEXTS], [0, 0.7, 0.7, 0, 0.7])
        # Each names how much to reason, since a model reads another prompt where a request names nothing and is short.
        self.assertEqual([options["reasoning_effort"] for _, options in dc.TEXTS], ["none"] * 3 + ["medium"] * 2)
        del self.fingerprints[3]["limits"]["probability_gap"]
        result = self.run_check(lambda said: said["b-chat"].update(texts=dict(TOLD, numbers=0, off=None, off_chance=None, off_limit=None)))
        self.assertEqual([["logprobs" in body for body in [body for _, body, _ in self.posted if body["model"] == model]] for model in self.CHAT],
                         [[True, False, False, True, False], [False] * 5, [True, False, False, True, False]])
        self.assertEqual(self.met(result), EVERY)
        self.assertTrue(self.report(result)[4].endswith("the API's own probabilities not compared, the model has no limit for them"))
        # Where it has one, they have to be there.
        result = self.run_check(lambda said: said["a-chat"].update(texts=dict(TOLD, numbers=99, off=None, off_chance=None)))
        self.assertEqual(self.met(result), self.without("new-worked-out"))
        self.assertTrue(self.report(result)[2].endswith("the API's own probabilities not compared, they are there for 99 of these tokens (needs 100)"))

    def test_answers_that_any_model_would_give_are_no_match_and_no_mismatch(self):
        result = self.run_check(lambda said: said["b-chat"].update(texts=dict(TOLD, result="CANNOT TELL", left_out=["of its length"])))
        self.assertEqual(self.met(result), self.without("new-worked-out"))
        self.assertEqual(self.report(result)[4:6], [self.TEXTS % "CANNOT TELL", "      its longer texts: one is left out, of its length"])
        for left_out in range(4):   # one can be cut inside a letter, two are no accident
            result = self.run_check(lambda said: said["b-chat"].update(texts=dict(TOLD, left_out=["why"] * left_out)))
            self.assertEqual(self.met(result), EVERY if left_out < 2 else self.without("new-worked-out"))
        self.shown = lambda top: [[token, -0.001 if n == 0 else -9.12345 - n] for n, (token, _) in enumerate(top)]
        result = self.run_check()
        self.assertEqual(self.worked_out(result)["a-chat"]["rows"][0][2][:2], [-0.001, -10.123])
        self.assertEqual(self.met(result), self.without("new-worked-out"))
        self.assertEqual(self.report(result)[1], self.LINE % ("a-chat", "CANNOT TELL", 0))

    def test_the_limits_are_those_of_each_models_fingerprint(self):
        self.fingerprints[3]["limits"] = {"average_gap": 0.5, "first_token": 0.7, "tail_gap": 1.5}

        def off(said):
            for one in said.values():
                one["rows"] = [[length, tokens, [value - 0.4 for value in values]] for length, tokens, values in one["rows"]]
        result = self.run_check(off)
        found = result["new"]["found"]
        self.assertEqual([(found[model]["result"], found[model]["limit"], found[model]["tail_limit"], found[model]["needs"]) for model in self.CHAT],
                         [("DOES NOT MATCH", 0.3, None, 30), ("matches", 0.5, 1.5, 35), ("DOES NOT MATCH", 0.3, None, 30)])
        said = "    b-chat: %s, the same most likely first token on 50 of 50 (needs 35), average gap 0.%s00 (limit 0.50), " \
               "typical gap among the others %s (limit 1.50), every answer signed"
        self.assertIn(said % ("matches", 4, "0.400"), self.report(result))
        # A model whose file limits them has to show all of its list.
        self.shown = lambda top: top[:4]

        def whole(said):
            said["b-chat"]["rows"] = [[length, ["b-chat %d" % n for n in range(20)], [round(-0.51234 - n, 3) for n in range(20)]]
                                      for length, _, _ in said["b-chat"]["rows"]]
        self.assertIn(said % ("DOES NOT MATCH", 0, "NOT READ"), self.report(self.run_check(whole)))

    def test_any_model_of_any_day_can_be_worked_out_again(self):
        self.failures = {"c-chat": 99}
        first, second = self.run_check(), dict(self.run_check(), run=8)
        path = saved([verified(first, first["date"] + "T12:00:00Z", 7, "a"), verified(second, second["date"] + "T13:00:00Z", 8, "a")])
        for model in ("a-chat", "b-chat"):
            for run, result in ((7, first), (8, second), (None, second)):
                told, asked = [], dc.unpacked(result["new"]["asked"])
                for texts, off, status in ((TOLD, 0, 0), (TOLD, 1, 1), (dict(TOLD, result="CANNOT TELL"), 0, 1)):
                    rows = [[length, tokens, [value - off for value in values]] for length, tokens, values in asked["models"][model]["rows"]]
                    with mock.patch.object(dc, "work_out", lambda one, keys: told.append((one, keys)) or {"model": one["model"], "rows": rows, "texts": texts}):
                        code, said = self.command("again", path, "--model", model, *(["--run", str(run)] if run else []))
                    self.assertEqual(code, status)
                    self.assertEqual(said.splitlines(), ["%s, run %d, worked out again here:" % (result["date"], result["run"]), self.LINE % (
                        model, "DOES NOT MATCH" if off else "matches", off), self.TEXTS % texts["result"]])
                self.assertEqual(told, [(dc.for_one(asked, model), KEYS)] * 3)
        for model, run in (("c-chat", 7), ("a-decision", 7), ("a-chat", 9)):
            with self.assertRaises(SystemExit) as stopped:
                self.command("again", path, "--model", model, "--run", str(run))
            self.assertEqual(str(stopped.exception), "%s answered no new questions there" % model)

    def test_the_results_from_before_are_read_like_the_others(self):
        result = self.run_check()
        rows = [{"question": "Q%d" % n, "prompt_tokens": 9, "top": [["t%d" % k, -0.5 - k] for k in range(20)]} for n in range(50)]
        old = dict((name, value) for name, value in result.items() if name != "new")
        old.update(version=1, new_questions={"model": "b-chat", "limits": {"typical_gap": 0.3, "first_token": 0.6}, "signed": True,
                                             "live": rows, "public": rows})
        self.assertEqual((self.met(old), self.report(old)), (EVERY, [self.HEAD, self.LINE % ("b-chat", "matches", 0)]))
        with mock.patch.object(dc, "work_out", lambda one, keys: {"model": "b-chat", "rows": [dc.short(row["top"], 9) for row in rows], "texts": None}):
            self.assertEqual(self.command("again", saved(old), "--model", "b-chat")[0], 0)
        old["new_questions"]["signed"] = False
        self.assertEqual(self.met(old), self.without("new-no-mismatch"))
        for changes in ({"public": None}, {"public": None, "live": []}, None):   # nothing worked out, nothing asked, not there at all
            old["new_questions"] = changes and dict(old["new_questions"], **changes)
            self.assertEqual((self.met(old), self.report(old)[-1]), (self.without("new-worked-out"), "  new questions: none were asked and worked out"))
        del old["new_questions"]
        self.assertEqual(self.met(old), self.without("new-worked-out"))

    @unittest.skipUnless(os.path.isdir(os.path.join(os.path.dirname(check_model.FINGERPRINTS), ".github")), "a copy without the workflows")
    def test_a_day_with_every_model_fits_where_github_has_to_carry_it(self):
        """All that one job hands on may be 1 MB, counted with two bytes for each letter, and one value 128 KB. The result goes from
        job to job in four parts of 100,000 bytes. Here for as many models as the workflow has room for. The lists are those of
        the published questions, and the texts as many words of the README as a text can have, in any order, two of them with a
        number for each word."""
        draw = random.Random(1)
        with open(os.path.join(os.path.dirname(check_model.FINGERPRINTS), "README.md"), encoding="utf-8") as handle:
            words = [word for word in handle.read().split() if word.isascii() and word.isalpha()]

        def text(options):
            request = json.dumps({"messages": [{"role": "user", "content": " ".join(draw.choices(words, k=40))}]}).encode()
            wrote = draw.choices(words, k=dc.PLAIN["max_tokens"])
            numbers = [{"token": word, "logprob": -draw.random(), "bytes": list(word.encode()), "top_logprobs": []} for word in wrote]
            answer = json.dumps(dict({"content": " ".join(wrote)}, **({"logprobs": numbers} if "logprobs" in options else {}))).encode()
            return [request.decode(), (answer[:-1] + b',"receipt":' + json.dumps(receipt_for(request, answer)).encode() + b"}").decode()]
        with open(os.path.join(os.path.dirname(check_model.FINGERPRINTS), *dc.DAILY.workflow.split("/")), encoding="utf-8") as handle:
            room = len(re.findall(r"(?m)^      new\d+: ", handle.read()))
        real = [one for _, one in REAL() if one["kind"] == "chat-first-token"]
        self.assertGreaterEqual(room, max(12, len(real)))
        chat = [dict(real[n % len(real)], model="%s-%d" % (real[n % len(real)]["model"], n)) for n in range(room)]
        rows = [[dc.short(row["top"], row["prompt_tokens"]) for row in one["rows"]] for one in chat]
        asked = {"day": "2026-12-31", "questions": make_fingerprint.new_questions(), "models": dict((one["model"], {
            "signed": True, "rows": some, "texts": [text(options) for _, options in dc.TEXTS]}) for one, some in zip(chat, rows))}
        packed, limit, all_of_a_job = dc.packed(asked), 128 * 1024 - 1, (1 << 20) // 2
        self.assertEqual(dc.unpacked(packed), asked)
        worked_out = [{"model": one["model"], "rows": some, "texts": TOLD} for one, some in zip(chat, rows)]
        found = [dc.compared(asked, one, ours["limits"]) for one, ours in zip(worked_out, chat)]
        self.assertLess(len(packed) + len(json.dumps(found)) + 25000, 400000, "a day's result, with what else it holds")
        self.assertLess(400000, all_of_a_job, "a result, whatever else its job hands on")
        self.assertLess(sum(len(json.dumps(dc.packed(one))) + 40 for one in worked_out), limit, "what the servers hand back together")
        paths = [os.path.join(tempfile.mkdtemp(), name) for name in ("result.json", "parts.json")]
        with open(paths[0], "w", encoding="utf-8") as handle:
            json.dump({"new": {"asked": packed}}, handle)
        self.assertEqual(self.command("parts", "--result", paths[0], "--to", paths[1])[0], 0)
        with open(paths[1], encoding="utf-8") as handle:
            parts = handle.read()
        self.assertLess(len(parts), all_of_a_job, "what all servers are given")
        self.assertEqual(set(json.loads(parts)["parts"]), set(asked["models"]))
        for one in json.loads(parts)["parts"].values():
            self.assertLess(len(json.dumps(one)), limit, "what each of them is given")


class Weights(Case):
    def held_at(self, **changes):
        """What a run says of a-chat's weights when Hugging Face holds something else."""
        for repository, said in changes.items():
            self.answers[self.at(repository + "/a-chat", ("a" if repository == "maker" else "b") * 40)] = said
        result = self.run_check()
        return [one["holds"] for one in result["weights"][0]["at"]], "weights-public" in self.met(result), result

    def test_the_very_files_of_every_fingerprint_are_looked_for(self):
        found, good, result = self.held_at()
        self.assertEqual((found, good), ([dc.SAME] * 2, True))
        self.assertEqual(result["weights"][0]["at"], [
            {"repository": "maker/a-chat", "revision": "a" * 40, "holds": dc.SAME, "terms": False},
            {"repository": "empiriolabsai/a-chat", "revision": "b" * 40, "holds": dc.SAME, "terms": False}])
        self.assertIn("  weights: the API names those of all 3 fingerprints, and Hugging Face holds the same files",
                      self.command("report", saved(result))[1].splitlines())

    def test_other_files_or_another_revision_are_never_the_same(self):
        for other in (held("a" * 40, dict(FILES, **{"model-2.safetensors": "3" * 64})), held("c" * 40), held("a" * 40, {}),
                      held("a" * 40, {"model-1.safetensors": "1" * 64}), {"sha": "a" * 40}):
            found, good, result = self.held_at(maker=other)
            self.assertEqual((found, good), ([dc.OTHER, dc.SAME], False))
        self.assertIn("  weights NOT SHOWN TO BE PUBLIC: a-chat: maker/a-chat holds OTHER FILES, empiriolabsai/a-chat holds the "
                      "same files", self.command("report", saved(result))[1].splitlines())
        self.assertTrue(self.held_at(maker=held("a" * 40, dict(FILES, more="4" * 64)))[1])   # one more file changes nothing

    def test_a_mirror_stands_in_for_a_repository_that_is_gone_and_the_report_says_so(self):
        for gone in (404, 401, 403):
            found, good, result = self.held_at(maker=gone)
            self.assertEqual((found, good), ([dc.GONE, dc.SAME], True))
        self.assertIn("  weights: a-chat: maker/a-chat holds no such revision, empiriolabsai/a-chat holds the same files",
                      self.command("report", saved(result))[1].splitlines())
        self.assertEqual(self.held_at(maker=404, empiriolabsai=404)[:2], ([dc.GONE] * 2, False))
        found, good, result = self.held_at(maker=held("a" * 40), empiriolabsai=500)
        self.assertEqual((found, good), ([dc.SAME, dc.UNREAD], True))
        self.assertIn("  weights: a-chat: maker/a-chat holds the same files, empiriolabsai/a-chat holds nothing that could be "
                      "read", self.command("report", saved(result))[1].splitlines())

    def test_the_parts_a_model_takes_from_other_repositories_are_looked_for_too(self):
        self.fingerprints[2].update(
            components=[{"role": "encoder", "weights": "other/encoder", "revision": "c" * 40}],
            adapters=[{"weights": "other/adapter", "revision": "d" * 40, "file": "fast.safetensors", "sha256": "5" * 64}])
        encoder, adapter = self.at("other/encoder", "c" * 40), self.at("other/adapter", "d" * 40)
        good = {encoder: held("c" * 40, {}), adapter: held("d" * 40, {"fast.safetensors": "5" * 64})}
        self.answers.update(good)
        result = self.run_check()
        self.assertEqual([(one["repository"], one["revision"], one["holds"]) for one in result["weights"][2]["parts"]],
                         [("other/encoder", "c" * 40, dc.SAME), ("other/adapter", "d" * 40, dc.SAME)])
        self.assertEqual((self.met(result), [entry["parts"] for entry in result["weights"][:2]]), (EVERY, [[], []]))
        for changes, said in (({encoder: 404}, "other/encoder, which it takes a part from, holds no such revision"),
                              ({encoder: held("e" * 40, {})}, "other/encoder, which it takes a part from, holds OTHER FILES"),
                              ({adapter: held("d" * 40, {"fast.safetensors": "6" * 64})},
                               "other/adapter, which it takes a part from, holds OTHER FILES"),
                              ({adapter: 500}, "other/adapter, which it takes a part from, holds nothing that could be read")):
            self.answers.update(good)
            self.answers.update(changes)
            result = self.run_check()
            self.assertNotIn("weights-public", self.met(result))
            self.assertIn("  weights NOT SHOWN TO BE PUBLIC: a-picture: " + said,
                          self.command("report", saved(result))[1].splitlines())

    def test_the_report_names_the_repositories_that_ask_for_their_terms_to_be_accepted(self):
        self.assertNotIn("terms", self.command("report", saved(self.run_check()))[1])
        self.answers[self.at("maker/a-decision", "a" * 40)] = dict(held("a" * 40), gated="auto")
        result = self.run_check()
        self.assertEqual([one["terms"] for entry in result["weights"] for one in entry["at"]], [False, False, True, False])
        self.assertEqual(self.met(result), EVERY)
        self.assertIn("  weights: Hugging Face asks you to accept the owner's terms before a download from maker/a-decision",
                      self.command("report", saved(result))[1].splitlines())

    def test_an_answer_that_does_not_come_is_asked_for_again_and_never_taken_for_another(self):
        self.assertEqual(self.held_at(maker=[500, 503, 500], empiriolabsai=held("b" * 40))[:2], ([dc.UNREAD, dc.SAME], True))
        self.assertEqual(self.held_at(maker=500, empiriolabsai=b"no JSON")[:2], ([dc.UNREAD] * 2, False))
        path = self.at("maker/a-chat", "a" * 40)
        self.assertEqual(self.asked.count(path), 6)
        self.asked.clear()
        self.assertEqual(self.held_at(maker=429)[0][0], dc.UNREAD)   # it waits as long as it is told, and not three times that
        self.assertEqual(self.asked.count(path), rc.WAITS + 1)

    def test_the_api_must_name_the_same_weights_for_every_model_it_lists(self):
        chat = self.fingerprints[0]
        for changes in ({"hugging_face_id": "other/a-chat"}, {"hugging_face_revision": "c" * 40}, {"hugging_face_revision": None},
                        {"hugging_face_mirror_id": None}, {"hugging_face_mirror_revision": "a" * 40}):
            self.answers["/v1/models"]["data"][0] = listed(chat, **changes)
            result = self.run_check()
            self.assertEqual([entry["api_names_them"] for entry in result["weights"]], [False, True, True])
            self.assertNotIn("weights-public", self.met(result))
        self.assertIn("  weights NOT SHOWN TO BE PUBLIC: a-chat: the API names other weights",
                      self.command("report", saved(result))[1].splitlines())
        self.answers["/v1/models"]["data"][0] = dict(listed(chat), native_inference=False)
        result = self.run_check()
        self.assertEqual((result["weights"][0]["api_names_them"], "weights-public" in self.met(result)), (None, False))
        self.assertIn("  weights NOT SHOWN TO BE PUBLIC: a-chat: the API does not list it",
                      self.command("report", saved(result))[1].splitlines())

    def test_every_fingerprint_must_carry_githubs_signature_that_it_was_made_again(self):
        result = self.run_check()
        self.assertEqual((result["made_again"], self.met(result)), ({"a-chat": True}, EVERY))
        self.assertIn("  fingerprints: GitHub made all 1 that it can make again from the public weights, and signed that they match",
                      self.command("report", saved(result))[1].splitlines())
        self.not_again = {"a-chat"}
        result = self.run_check()
        self.assertEqual((result["made_again"], self.met(result)), ({"a-chat": False}, [name for name in EVERY if name != "made-again"]))
        self.assertIn("  fingerprints: GITHUB HAS NOT SIGNED that it made the one of a-chat again",
                      self.command("report", saved(result))[1].splitlines())
        del result["made_again"]   # the first days do not say
        self.assertEqual(self.met(result), [name for name in EVERY if name != "made-again"])
        self.assertNotIn("fingerprints: ", self.command("report", saved(result))[1])

    def test_a_native_model_without_a_fingerprint_is_named(self):
        self.answers["/v1/models"]["data"].append({"id": "a-new-one", "native_inference": True})
        result = self.run_check()
        self.assertEqual((result["without_fingerprint"], self.met(result)), (["a-new-one"], [n for n in EVERY if n != "weights-public"]))
        self.assertIn("  weights NOT SHOWN TO BE PUBLIC: a-new-one: it has no fingerprint here",
                      self.command("report", saved(result))[1].splitlines())
        self.answers["/v1/models"] = 500
        self.assertNotIn("weights-public", self.met(self.run_check()))


class KeysAndStatement(Case):
    def test_the_api_must_publish_the_keys_of_this_repository(self):
        second = Signer(b"\x08" * 32).listed("retired")
        for published, same in (([dict(KEYS[0], note="x")], True), (KEYS + [second], False), ([second], False), ([], False),
                                ([dict(KEYS[0], status="retired")], False)):
            self.answers["/v1/receipts/keys"] = {"keys": published}
            result = self.run_check()
            self.assertEqual((result["keys"], result["keys_same"], "keys-same" in self.met(result)), (published, same, same))
        for broken in (500, 404, b"no JSON"):
            self.answers["/v1/receipts/keys"] = broken
            result = self.run_check()
            self.assertEqual((result["keys"], result["keys_same"]), (None, False))
        self.assertIn("  receipt keys: the API publishes OTHERS THAN the ones in this repository",
                      self.command("report", saved(result))[1].splitlines())

    def test_the_statement_is_kept_whole_and_must_be_signed_and_current(self):
        good = self.answers["/v1/verification"]
        result = self.run_check()
        self.assertEqual((result["statement"], result["statement_problem"]), (good, None))
        self.assertTrue(rc.check_statement(result["statement"], KEYS)[0])
        self.assertEqual(self.command("report", saved(result))[1].splitlines()[8],
                         "  EmpirioLabs' own signed results: 1 of 2 models match, its privacy test's links opened: 0")
        old, unread = "it was not issued in the last 26 hours", "it could not be read"
        empty = "it names no models or no privacy test"
        for said, problem in ((dict(good, models=[]), "the signature is not valid"), (statement(hours=27), old),
                              (statement(hours=-1), old), (signed(dict(good, issued_at="now")), old), (404, unread),
                              (500, unread), (["x"], "this is not a statement"), (signed(dict(good, models=[])), empty),
                              (signed(dict(good, models=["x"])), empty), (signed(dict(good, privacy_test=None)), empty)):
            self.answers["/v1/verification"] = said
            result = self.run_check()
            self.assertEqual(self.met(result), [name for name in EVERY if name != "statement-signed"])
            self.assertEqual(self.command("report", saved(result))[1].splitlines()[8],
                             "  EmpirioLabs' own results: NOT VERIFIED, " + problem)


class Command(Case):
    def test_a_run_writes_its_result_and_what_is_to_be_worked_out_and_never_the_key(self):
        folder = tempfile.mkdtemp()
        paths = [os.path.join(folder, name) for name in ("result.json", "parts.json", "part.json", "worked-out.json")]
        self.says = {"a-chat": [OSError("sk-secret"), 0]}
        code, said = self.command("run", "--result", paths[0], EMPIRIOLABS_API_KEY="sk-secret\n", GITHUB_RUN_NUMBER="12", GITHUB_RUN_ATTEMPT="2")
        self.assertEqual(self.command("parts", "--result", paths[0], "--to", paths[1])[0], 0)
        written = []
        for path in paths[:2]:
            with open(path, encoding="utf-8") as handle:
                written.append(handle.read())
        # GitHub passes each on as one line.
        self.assertEqual((code, "sk-secret" in said + "".join(written), "\n" in "".join(written)), (0, False, False))
        result, parts = map(json.loads, written)
        self.assertEqual([result[name] for name in ("version", "date", "run", "attempt")], [2, sr.utc_today().isoformat(), 12, 2])
        self.assertEqual({key for _, _, key, _ in self.checked + self.askers} | {key for _, _, key in self.posted}, {"sk-secret"})
        whole = dc.unpacked(result["new"]["asked"])
        self.assertEqual((parts["models"], list(parts["parts"]), result["new"]["found"]), (["a-chat"], ["a-chat"], {}))
        self.assertEqual(dc.unpacked(parts["parts"]["a-chat"]), dc.for_one(whole, "a-chat"))
        self.assertEqual((len(whole["questions"]), [one for one in whole["questions"] if one in said]), (50, []))
        self.assertIn("a-chat could not be checked: OSError", said)
        with open(paths[2], "w", encoding="utf-8") as handle:
            json.dump(parts["parts"]["a-chat"], handle)
        with mock.patch.object(dc, "work_out", lambda one, keys: {"rows": [one == dc.for_one(whole, "a-chat"), keys == KEYS]}):
            self.assertEqual(self.command("work-out", "--part", paths[2], "--to", paths[3])[0], 0)
        with open(paths[3], encoding="utf-8") as handle:
            self.assertEqual(dc.unpacked(json.load(handle)), {"rows": [True, True]})
        self.failures = {"a-chat": 99}   # nothing is to be worked out for a model that did not answer
        code, _ = self.command("run", "--result", paths[0], EMPIRIOLABS_API_KEY="k", GITHUB_RUN_NUMBER="13", GITHUB_RUN_ATTEMPT="1")
        self.assertEqual((code, self.command("parts", "--result", paths[0], "--to", paths[1])[0]), (0, 0))
        with open(paths[1], encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), {"models": [], "parts": {}})

    def test_the_report_reads_what_github_prints(self):
        result = self.run_check()
        said = [verified(json.loads(json.dumps(result)), "2027-01-02T09:00:00Z", 7, "b"),
                verified(result, "2026-12-31T12:00:00Z", 5, "a")]
        with mock.patch.object(dc.DAILY, "changed_since", {"a": [], "b": ["check_model.py"]}.get), \
                mock.patch.object(dc.DAILY, "days_without", lambda results: ["2027-01-01"]):
            code, out = self.command("report", saved(said))
        lines = out.splitlines()
        self.assertEqual((code, lines[0], lines[9:11], lines[11], lines[20:22], lines[22:]), (
            0, "2026-12-31, run 5: 2 of 2 chat and decision models match with every answer signed",
            ["  commit a, the same code as here", "  https://run/5"],
            "2027-01-02, run 7: 2 of 2 chat and decision models match with every answer signed",
            ["  commit b, NOT the same code as here: check_model.py", "  https://run/7"],
            ["days without a result: 2027-01-01", "runs without a result here: none (Sigstore's public log has 0 of the 2 "
             "above)"]))
        self.assertEqual(self.command("report", saved(said), "--require", "models-match")[0], 0)
        said[0]["verificationResult"]["statement"]["predicate"]["models"][0]["matches"] = False
        self.assertEqual(self.command("report", saved(said), "--require", "models-match")[0], 1)

    def test_the_report_adds_up_what_one_day_is_too_short_to_show(self):
        def days(*gaps, away=True):
            said = []
            for number, gap in enumerate(gaps):
                result = json.loads(json.dumps(whole))
                result["new"]["found"]["a-chat"]["average_gap"] = gap
                result["new"]["found"]["a-chat"]["texts"]["off"] = away and gap / 5
                said.append(verified(dict(result, run=number), "2027-01-%02dT12:00:00Z" % (number + 1), number, "a"))
            return self.command("report", saved(said))[1]
        whole = self.run_check()
        self.assertNotIn("On average", days(*[0.1] * 7))
        line = "\nOn average over all results, and over the last 7:\n  a-chat: average gap on the new questions 0.150 and 0.200"
        self.assertIn(line + ", the API's own probabilities 3.0 and 4.0 points away\ndays without", days(*[0.1] * 7 + [0.2] * 7))
        self.assertIn(line + "\ndays without", days(*[0.1] * 7 + [0.2] * 7, away=None))

    def test_no_result_is_no_good_result(self):
        for requirement in ((), ("--require", "models-match")):
            code, out = self.command("report", saved([]), *requirement)
            self.assertEqual((code, out.split(":")[0]), (1, "days without a result"))
        for name in ("models", "weights"):
            self.assertLess(len(self.met(dict(self.run_check(), **{name: []}))), len(EVERY))


if __name__ == "__main__":
    unittest.main()
