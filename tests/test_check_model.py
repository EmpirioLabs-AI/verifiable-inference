"""Offline tests of check_model.py: a model matches its own fingerprint and another's numbers do not, a prompt that
reached the model changed never matches, near-certain questions alone can never say "matches", framing the API leaves
out is skipped by position, an API without a list of alternatives is read from sampled answers, and every fingerprint
is run by the check of its kind. Run with: python -m unittest discover -s tests"""
import contextlib
import copy
import io
import json
import math
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_model as cm  # noqa: E402


def load(name):
    with open(os.path.join(ROOT, "fingerprints", name), encoding="utf-8") as handle:
        return json.load(handle)


ALL = sorted(name for name in os.listdir(os.path.join(ROOT, "fingerprints")) if name.endswith(".json"))
FINGERPRINTS = [name for name in ALL if load(name).get("kind", "chat-first-token") == "chat-first-token"]


def answers_from(fingerprint, offset=0):
    """What the API would return if it served exactly the fingerprinted weights."""
    return [(copy.deepcopy(row["top"]), row["prompt_tokens"] + offset) for row in fingerprint["rows"]]


def score(fingerprint, answers):
    return cm.score(fingerprint["rows"], answers, fingerprint.get("limits") or {})


def near_certain(n=50, tail=0.0):
    """A fingerprint whose every question is near-certain (top token above 99%), and answers that move only the tail."""
    rows = [{"question": "q%d" % i, "prompt_tokens": 30,
             "top": [["A%d" % i, -0.001]] + [["t%d_%d" % (i, j), -8.0 - j] for j in range(19)]} for i in range(n)]
    answers = [([["A%d" % i, -0.001]] + [["t%d_%d" % (i, j), -8.0 - j - tail] for j in range(19)], 30) for i in range(n)]
    return {"rows": rows, "limits": {"average_gap": 0.15, "first_token": 0.8}, "system": "s"}, answers


class Verdict(unittest.TestCase):
    def test_every_fingerprint_matches_its_own_numbers(self):
        for name in FINGERPRINTS:
            fingerprint = load(name)
            verdict = score(fingerprint, answers_from(fingerprint))
            self.assertEqual(verdict["result"], "matches", name)
            self.assertEqual(verdict["average_gap"], 0.0, name)

    def test_another_models_numbers_do_not_match(self):
        for first in FINGERPRINTS:
            for second in FINGERPRINTS:
                if first == second:
                    continue
                a, b = load(first), load(second)
                if [r["question"] for r in a["rows"]] != [r["question"] for r in b["rows"]]:
                    continue
                answers = [(row["top"], ra["prompt_tokens"]) for row, ra in zip(b["rows"], a["rows"])]
                self.assertEqual(score(a, answers)["result"], "DOES NOT MATCH", (first, second))

    def test_a_prompt_one_token_longer_or_shorter_than_the_one_that_was_sent_does_not_match(self):
        fingerprint = load(FINGERPRINTS[0])
        self.assertEqual(score(fingerprint, answers_from(fingerprint))["result"], "matches")
        for offset in (-1, 1, 57):
            verdict = score(fingerprint, answers_from(fingerprint, offset=offset))
            self.assertEqual((verdict["result"], verdict["prompt_as_sent"], verdict["offsets"]), ("DOES NOT MATCH", False, [offset]))
        uneven = answers_from(fingerprint)
        uneven[0] = (uneven[0][0], uneven[0][1] + 1)
        self.assertEqual((score(fingerprint, uneven)["result"], score(fingerprint, uneven)["offsets"]), ("DOES NOT MATCH", [0, 1]))

    def test_numbers_moved_past_the_limit_do_not_match(self):
        fingerprint = load(FINGERPRINTS[0])
        limit = fingerprint["limits"]["average_gap"]
        moved = [([[token, value - 2 * limit] for token, value in top], length) for top, length in answers_from(fingerprint)]
        self.assertEqual(score(fingerprint, moved)["result"], "DOES NOT MATCH")

    def test_no_single_question_decides_the_average_gap(self):
        fingerprint = load(FINGERPRINTS[0])
        answers = answers_from(fingerprint)
        for change in (lambda top: [["another", -0.1]], lambda top: [[token, value - 90] for token, value in top]):
            changed = [(change(answers[0][0]), answers[0][1])] + answers[1:]
            self.assertAlmostEqual(score(fingerprint, changed)["average_gap"], cm.MOST / len(answers))
        everything = [([[token, value - 90] for token, value in top], length) for top, length in answers]
        self.assertEqual((score(fingerprint, everything)["average_gap"], score(fingerprint, everything)["result"]), (cm.MOST, "DOES NOT MATCH"))

    def test_missing_or_empty_answers_never_match(self):
        fingerprint = load(FINGERPRINTS[0])
        self.assertEqual(score(fingerprint, answers_from(fingerprint)[:-1])["result"], "DOES NOT MATCH")
        empty = [([], length) for _, length in answers_from(fingerprint)]
        self.assertEqual(score(fingerprint, empty)["result"], "DOES NOT MATCH")

    def test_a_full_list_is_held_to_the_likely_tokens_it_leaves_out(self):
        for name in ("qwen3-5-4b", "qwen3-5-9b"):
            fingerprint, limit = load(name + ".json"), 0.3
            fingerprint["limits"] = {"average_gap": limit, "first_token": 0.6}

            def said(top_of):
                return score(fingerprint, [(top_of(sorted(row["top"], key=lambda one: -one[1])), row["prompt_tokens"])
                                           for row in fingerprint["rows"]])
            # The right first choice of every question, and 19 tokens the public weights do not name.
            for made_up in (lambda best: -20.0, lambda best: math.log(max(1e-9, 1 - math.exp(best)) / 19), lambda best: best,
                            lambda best: min(best, -2.0)):   # the last would read as close, but comes to more than 100%
                verdict = said(lambda top: top[:1] + [["made up %d" % n, made_up(top[0][1])] for n in range(19)])
                self.assertEqual((verdict["same_first"], verdict["result"]), (50, "DOES NOT MATCH"), name)
                self.assertGreater(verdict["average_gap"], limit)
            self.assertEqual(said(lambda top: top[:1] * 20)["result"], "DOES NOT MATCH")
            # Likely enough to pass for those they stand in for, they come to more than 100%.
            self.assertEqual(said(lambda top: top[:1] + [["made up %d" % n, max(top[1][1], -2.0)] for n in range(19)])["average_gap"], cm.MOST)
            # Two honest runs differ in the least likely ones: that changes next to nothing.
            verdict = said(lambda top: top[:17] + [["another %d" % n, top[17][1]] for n in range(3)])
            self.assertEqual((verdict["result"], verdict["average_gap"] < 0.01), ("matches", True))
            # Tokens read from sampled answers are no full list.
            self.assertEqual((said(lambda top: top[:1])["result"], said(lambda top: top[:1])["average_gap"]), ("matches", 0.0))
            self.assertEqual(said(lambda top: [["another", -0.1]])["average_gap"], cm.MOST)

    def test_a_limit_on_the_other_alternatives_needs_every_list_in_full(self):
        fingerprint = load("qwen3-5-9b.json")
        fingerprint["limits"] = {"average_gap": 0.3, "first_token": 0.6, "tail_gap": 1.0}
        answers = answers_from(fingerprint)
        self.assertEqual(score(fingerprint, answers)["result"], "matches")
        # Four right tokens for a question, as samples would give them, for every question or for the last.
        few = [(top[:4], length) for top, length in answers]
        for some in (few, answers[:-1] + few[-1:]):
            self.assertEqual((score(fingerprint, some)["result"], score(fingerprint, some)["tail_gap"]), ("DOES NOT MATCH", None))
        del fingerprint["limits"]["tail_gap"]
        self.assertEqual(score(fingerprint, few)["result"], "matches")

    def test_the_right_numbers_with_another_first_choice_are_not_enough(self):
        others = [["t%d" % n, -6.0 - n] for n in range(18)]
        rows = [{"question": "q%d" % n, "prompt_tokens": 30, "top": [["A", -0.70], ["B", -0.72]] + others} for n in range(50)]
        limits = {"average_gap": 0.3, "first_token": 0.6, "tail_gap": 1.0}
        for swapped, result in ((0, "matches"), (20, "matches"), (21, "DOES NOT MATCH"), (50, "DOES NOT MATCH")):
            verdict = cm.score(rows, [([["A", -0.72], ["B", -0.70]] + others if n < swapped else rows[n]["top"], 30) for n in range(50)], limits)
            self.assertEqual((verdict["result"], verdict["same_first"], verdict["average_gap"] < 0.03), (result, 50 - swapped, True))

    def test_near_certain_questions_alone_cannot_say_matches(self):
        fingerprint, answers = near_certain(tail=3.0)
        # Every first token agrees and the weighted gap is tiny, yet the tail moved by 3: without a tail limit the
        # check cannot tell, and with one it does not match.
        self.assertEqual(score(fingerprint, answers)["result"], "CANNOT TELL")
        fingerprint["limits"]["tail_gap"] = 0.5
        self.assertEqual(score(fingerprint, answers)["result"], "DOES NOT MATCH")
        same, answers = near_certain(tail=0.0)
        same["limits"]["tail_gap"] = 0.5
        self.assertEqual(score(same, answers)["result"], "matches")
        # One of the 19 alternatives, and 18 tokens the public weights do not name.
        made_up = [(top[:2] + [["made up %d" % n, -8.5] for n in range(18)], length) for top, length in answers]
        self.assertEqual(score(same, made_up)["result"], "DOES NOT MATCH")


class FakeAPI:
    """The live API as check_receipt.post returns it: (request bytes, response bytes)."""

    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def __call__(self, path, body, key, timeout=120):
        self.sent.append(body)
        data = self.reply(body)
        return json.dumps(body).encode(), json.dumps(data).encode()


def answer(entries, prompt_tokens=30):
    return {"choices": [{"index": 0, "logprobs": {"content": entries}}], "usage": {"prompt_tokens": prompt_tokens}}


def entry(token, logprob, alternatives=None):
    return {"token": token, "logprob": logprob, "top_logprobs": alternatives if alternatives is not None else
            [{"token": token, "logprob": logprob}] + [{"token": "x%d" % i, "logprob": -9.0 - i} for i in range(19)]}


class Asking(unittest.TestCase):
    def setUp(self):
        self.real = cm.check_receipt.post

    def tearDown(self):
        cm.check_receipt.post = self.real

    def test_framing_the_api_leaves_out_is_skipped_by_asking_for_more_tokens(self):
        api = FakeAPI(lambda body: answer([] if body["max_tokens"] == 1 else [entry("Name", -0.001)]))
        cm.check_receipt.post = api
        asker = cm.Asker("m", {"system": "s"}, "key", None)
        top, length = asker.top("q")
        self.assertEqual(top[0], ["Name", -0.001])
        self.assertEqual([b["max_tokens"] for b in api.sent], [1, cm.ROOM])

    def test_an_answer_without_log_probabilities_is_an_error_not_a_verdict(self):
        cm.check_receipt.post = FakeAPI(lambda body: {"choices": [{"index": 0}], "usage": {}})
        with self.assertRaises(ValueError):
            cm.Asker("m", {"system": "s"}, "key", None).top("q")

    def test_an_api_without_a_list_of_alternatives_is_read_from_samples(self):
        draws = iter([("Apple", -0.1), ("Apple", -0.1), ("Apple", -0.1), ("Pear", -2.3), ("Apple", -0.1)])

        def reply(body):
            token, value = next(draws)
            return answer([entry(token, value, alternatives=[{"token": "glued", "logprob": value}])])
        api = FakeAPI(reply)
        cm.check_receipt.post = api
        rows = [{"question": "q", "prompt_tokens": 30, "top": [["Apple", -0.1], ["Pear", -2.3]]}]
        verdict, receipts, sampled = cm.run_check("m", {"system": "s", "rows": rows, "limits": {}}, "key", None)
        self.assertEqual(sampled, 1)
        # One request for the list (one alternative came back), then four samples, the first at temperature 0.
        self.assertEqual([b["temperature"] for b in api.sent], [1.0, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(verdict["same_first"], 1)

    def test_an_api_without_lists_is_asked_for_one_only_once_and_must_count_every_prompt_alike(self):
        rows = [{"question": "q%d" % n, "prompt_tokens": 30, "top": [["Apple", -0.1]]} for n in range(3)]
        for lengths, as_sent in (((30, 30), True), ((30, 87), False)):
            cm.check_receipt.post = api = FakeAPI(lambda body: answer([entry("Apple", -0.1, alternatives=[])], lengths[len(api.sent) % 2]))
            verdict, _, sampled = cm.run_check("m", {"system": "s", "rows": rows, "limits": {}}, "key", None)
            self.assertEqual((len(api.sent), sampled, verdict["prompt_as_sent"]), (1 + 3 * cm.SAMPLES, 3, as_sent))

    def test_a_server_error_is_tried_again_and_any_other_refusal_is_final(self):
        for status, times in ((503, 4), (500, 4), (429, 1), (402, 1)):  # check_receipt.post waited for the 429
            asked = []

            def post(path, body, key, timeout):
                asked.append(path)
                raise cm.urllib.error.HTTPError("u", status, "x", {}, None)
            cm.check_receipt.post = post
            with mock.patch.object(cm.time, "sleep"), self.assertRaises(cm.urllib.error.HTTPError):
                cm._post({}, "key")
            self.assertEqual(asked, ["/chat/completions"] * times, status)

    def test_every_answer_receipt_is_checked_when_keys_are_given(self):
        cm.check_receipt.post = FakeAPI(lambda body: answer([entry("A", -0.1)]))
        asker = cm.Asker("m", {"system": "s"}, "key", [])
        asker.top("q")
        self.assertEqual(asker.receipts, [(False, "the response carries no receipt")])

    def test_a_caller_can_send_through_its_own_post(self):
        calls = []

        def post(body, key):
            calls.append(body["max_tokens"])
            return b"{}", json.dumps(answer([entry("A", -0.1)])).encode()
        rows = [{"question": "q", "prompt_tokens": 30, "top": [["A", -0.1]] + [["x%d" % i, -9.0 - i] for i in range(19)]}]
        verdict, _, sampled = cm.run_check("m", {"system": "s", "rows": rows, "limits": {}}, "key", None, post=post)
        self.assertEqual((calls, sampled, verdict["same_first"]), ([1], 0, 1))

    def test_every_fingerprint_is_of_a_kind_this_script_checks(self):
        for name in ALL:
            self.assertIn(cm.load_fingerprint(os.path.join(ROOT, "fingerprints", name)).get("kind", "chat-first-token"),
                          cm.KINDS, name)

    def test_all_runs_every_fingerprint_through_the_check_of_its_kind(self):
        seen = []

        def chat(model, fingerprint, key, keys, samples=cm.SAMPLES, post=None):
            seen.append((model, "chat-first-token"))
            return score(fingerprint, answers_from(fingerprint)), [], 0

        def other(kind):
            def check_one(model, path, key, fingerprint=None, keys=None):
                seen.append((model, kind))
                return 0
            return check_one
        with mock.patch.object(cm, "run_check", chat), \
                mock.patch.object(cm.check_transcription, "check_one", other("transcription")), \
                mock.patch.object(cm.check_decision, "check_one", other("decision")), \
                mock.patch.object(cm.check_image, "check_one", other("image")), \
                mock.patch.object(cm.check_ocr, "check_one", other("ocr")), \
                mock.patch.object(cm.check_audio, "check_one", other("audio")), \
                mock.patch.object(cm.check_video, "check_one", other("video")), \
                mock.patch.object(cm.check_mesh, "check_one", other("mesh")), \
                mock.patch.dict(os.environ, {"EMPIRIOLABS_API_KEY": "not-a-key"}), contextlib.redirect_stdout(io.StringIO()):
            code = cm.main(["--all", "--keys", "none"])
        self.assertEqual(code, 0)
        self.assertEqual(seen, [(name[:-len(".json")], load(name).get("kind", "chat-first-token")) for name in ALL])
        self.assertTrue({"chat-first-token", "transcription", "decision", "image"} <= {kind for _, kind in seen})

    def test_the_request_is_the_documented_one_and_a_file_can_add_settings(self):
        body = cm.request_body("m", {"system": "s", "request": {"reasoning_effort": "low"}}, "q")
        self.assertEqual(body["messages"], [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])
        self.assertEqual((body["max_tokens"], body["logprobs"], body["top_logprobs"], body["reasoning_effort"]),
                         (1, True, cm.TOP, "low"))


if __name__ == "__main__":
    unittest.main()
