"""Offline tests of daily_check.py, against a local server that stands in for the API and for Hugging Face. Run with:
python -m unittest discover -s tests"""
import contextlib
import http.server
import io
import json
import os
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
import signed_runs as sr  # noqa: E402
from test_check_receipt import KEYS, Signer  # noqa: E402
from test_check_statement import FACTS, signed  # noqa: E402
from test_signed_runs import saved, verified  # noqa: E402

REAL = dc.fingerprints   # each test puts others in its place
FILES = {"model-1.safetensors": "1" * 64, "model-2.safetensors": "2" * 64}


def fingerprint(model, kind="chat-first-token", mirror=False):
    said = {"model": model, "kind": kind, "weights": "maker/" + model, "revision": "a" * 40, "weight_files_sha256": FILES}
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
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.asked = self.asked = []
        self.fingerprints = [fingerprint("a-chat", mirror=True), fingerprint("a-decision", "decision"), fingerprint("a-picture", "image")]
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
                      mock.patch.object(check_model, "check_one", self.check_one)):
            patch.start()
            self.addCleanup(patch.stop)
        self.checked = []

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

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return dc.run_check(7, 1, "sk-secret", KEYS)

    def met(self, result):
        return [name for name in sorted(dc.REQUIREMENTS) if self.command("report", saved(result), "--require", name)[0] == 0]

    def command(self, *argv, **environment):
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(out):
            code = dc.main(list(argv))
        return code, out.getvalue()


EVERY = ["keys-same", "models-match", "statement-signed", "weights-public"]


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
        self.assertEqual(self.command("report", saved(result))[1].splitlines()[4],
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
            self.assertEqual(self.command("report", saved(result))[1].splitlines()[4],
                             "  EmpirioLabs' own results: NOT VERIFIED, " + problem)


class Command(Case):
    def test_a_run_writes_its_result_and_never_the_key(self):
        path = os.path.join(tempfile.mkdtemp(), "result.json")
        self.says = {"a-chat": [OSError("sk-secret"), 0]}
        code, said = self.command("run", "--result", path, EMPIRIOLABS_API_KEY="sk-secret\n", GITHUB_RUN_NUMBER="12",
                                  GITHUB_RUN_ATTEMPT="2")
        with open(path, encoding="utf-8") as handle:
            written = handle.read()
        self.assertEqual((code, "sk-secret" in said + written, "\n" in written), (0, False, False))
        result = json.loads(written)
        self.assertEqual([result[name] for name in ("version", "date", "run", "attempt")], [1, sr.utc_today().isoformat(), 12, 2])
        self.assertEqual({key for _, _, key, _ in self.checked}, {"sk-secret"})
        self.assertIn("a-chat could not be checked: OSError", said)

    def test_the_report_reads_what_github_prints(self):
        result = self.run_check()
        said = [verified(json.loads(json.dumps(result)), "2027-01-02T09:00:00Z", 7, "b"),
                verified(result, "2026-12-31T12:00:00Z", 5, "a")]
        with mock.patch.object(dc.DAILY, "changed_since", {"a": [], "b": ["check_model.py"]}.get), \
                mock.patch.object(dc.DAILY, "days_without", lambda results: ["2027-01-01"]):
            code, out = self.command("report", saved(said))
        lines = out.splitlines()
        self.assertEqual((code, lines[0], lines[5:7], lines[7], lines[12:14], lines[14:]), (
            0, "2026-12-31, run 5: 2 of 2 chat and decision models match with every answer signed",
            ["  commit a, the same code as here", "  https://run/5"],
            "2027-01-02, run 7: 2 of 2 chat and decision models match with every answer signed",
            ["  commit b, NOT the same code as here: check_model.py", "  https://run/7"],
            ["days without a result: 2027-01-01", "runs without a result here: none (Sigstore's public log has 0 of the 2 "
             "above)"]))
        self.assertEqual(self.command("report", saved(said), "--require", "models-match")[0], 0)
        said[0]["verificationResult"]["statement"]["predicate"]["models"][0]["matches"] = False
        self.assertEqual(self.command("report", saved(said), "--require", "models-match")[0], 1)

    def test_no_result_is_no_good_result(self):
        for requirement in ((), ("--require", "models-match")):
            code, out = self.command("report", saved([]), *requirement)
            self.assertEqual((code, out.split(":")[0]), (1, "days without a result"))
        for name in ("models", "weights"):
            self.assertLess(len(self.met(dict(self.run_check(), **{name: []}))), len(EVERY))


if __name__ == "__main__":
    unittest.main()
