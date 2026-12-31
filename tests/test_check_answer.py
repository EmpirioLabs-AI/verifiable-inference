"""Offline tests of check_answer.py: what it takes from an exchange, what it refuses and how it decides. The weights are
stand-ins here; tests/test_public_weights.py judges answers with real ones. Run with: python -m unittest discover -s tests"""
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_answer  # noqa: E402
import check_receipt  # noqa: E402
import make_fingerprint  # noqa: E402
from test_check_receipt import KEYS, receipt_for  # noqa: E402

CHAT, OTHER = "qwen3-5-4b", "qwen3-5-9b"
TEXT = ("It is blue because air scatters blue light more than red light, in every direction, all day long and everywhere. "
        "At sunset the light comes a longer way through the air, so that most of the blue is gone and the red is left.")
TALK = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Why?"}]
OFF = 0.045   # the limit for the API's own probabilities here


class Letters:
    """A stand-in for a model's tokenizer and template: a token for every letter, 0 after the answer, 1 after the reasoning."""
    asked = []

    def __init__(self, folder, chat):
        assert folder == "no weights" and chat["reasoning"][1] == "</think>"

    def text(self, tokens):
        return "".join(chr(token) for token in tokens)

    def tokens(self, text):
        return [ord(letter) for letter in text]

    def prompt(self, messages, day, effort, reasons, limit):
        self.asked.append((day, effort, reasons, limit))
        return [ord(letter) for one in messages for letter in one["role"][0] + one["content"]] + [2 + reasons]

    def before_the_first_token(self):
        return [2, 3]

    def answer(self, reasoning, text, ended):
        ends = [1] if reasoning and (text or ended) else []
        thought = self.tokens(reasoning)
        return thought + ends + self.tokens(text) + [0] * ended, range(len(thought), len(thought) + len(ends))


class Joined(Letters):
    """The same, with one token for "th", one for "he" and one for "re", two for the letter "é", and others for a "Z" and
    an "ere" that stand by themselves."""
    TOKENS = {"th": [300], "he": [301], "re": [302], "é": [303, 304]}

    def text(self, tokens):
        return "".join({300: "th", 301: "he", 302: "re", 303: check_answer.BROKEN, 304: check_answer.BROKEN, 305: "Z", 306: "ere"}.get(token) or
                       chr(token) for token in tokens).replace(check_answer.BROKEN * 2, "é")

    def tokens(self, text):
        return [305] if text == "Z" else [306] if text == "ere" else [
            token for one in re.findall("th|he|re|.", text, re.S) for token in self.TOKENS.get(one) or [ord(one)]]


def kept(text=TEXT, finish="stop", counted=0, messages=TALK, model=CHAT, signed=None, more=(), thought="", counted_in=0, numbers=None, names=None,
         **fields):
    """The two bodies of an exchange, signed; the API counts `counted` tokens more than there are, and `counted_in` more read, and
    names `numbers` as the log-probabilities of the last tokens it wrote, which are `names` or what they were."""
    letters = thought + chr(1) * bool(thought and (text or finish == "stop")) + (text or "") + chr(0) * (finish == "stop")
    wrote, numbers_of = len(letters), numbers or []
    names = names or letters[max(0, wrote - len(numbers_of)):] + "?" * (len(numbers_of) - wrote)
    named = [{"token": name, "logprob": number, "bytes": [], "top_logprobs": []} for name, number in zip(names, numbers_of)]
    request = json.dumps(dict({"model": model, "messages": messages}, **fields)).encode()
    usage = {"prompt_tokens": sum(1 + len(one["content"] or "") for one in messages) + 1 + counted_in, "completion_tokens": wrote + counted}
    if fields.get("stream"):
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}] + [
            {"choices": [{"index": 0, "delta": {"reasoning_content": one, "reasoning": one}, "finish_reason": None}]}
            for one in re.findall(".{1,9}", thought)] + [
            {"choices": [{"index": 0, "delta": {"content": text[n:n + 9]}, "finish_reason": None}]} for n in range(0, len(text), 9)] + [
            {"choices": [{"index": 0, "delta": {}, "logprobs": {"content": [one]}}]} for one in named] + [
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}, {"choices": [], "usage": usage}]
        body = b"".join(b"data: " + json.dumps(one).encode() + b"\n\n" for one in events) + b": keep-alive\n\ndata: [DONE]\n\n"
        return request, body + b": receipt " + json.dumps(receipt_for(request, body, model=signed or model)).encode() + b"\n\n"
    said = dict({"role": "assistant", "content": text}, **({"reasoning_content": thought, "reasoning": thought} if thought else {}))
    said = dict({"message": said, "finish_reason": finish}, **({} if numbers is None else {"logprobs": {"content": named}}))
    body = json.dumps(dict({"choices": [said], "usage": usage}, **dict(more))).encode()
    return request, body[:-1] + b',"receipt":' + json.dumps(receipt_for(request, body, model=signed or model)).encode() + b"}"


class AnyAnswer(unittest.TestCase):
    def setUp(self):
        published, self.limits = make_fingerprint.published, {"average_gap": 0.2, "first_token": 0.7, "probability_gap": OFF}
        patch = mock.patch.object(make_fingerprint, "published", lambda model: dict(
            published(model), **({"limits": self.limits} if model == CHAT else {})))
        patch.start()
        self.addCleanup(patch.stop)

    def check(self, *exchanges, gap=0.0, foreign=0.0, moved=0.0, allowed=0.0, choice=1.0, off=math.nan, drop=0, more=(), chat=Letters):
        """(the exit status or what it stopped with, what it printed, the texts whose weights it went for). The weights give
        every place the same numbers, but for how far the API's own are from theirs, which can be a list."""
        printed, judged, listed = io.StringIO(), [], []
        Letters.asked = []

        def places(model, texts):
            assert model == "a %s from the weights" % ("copy" if more else "model")
            judged.extend(texts)
            count = sum(len(one[2]) for one in texts)
            return [(gap, foreign, moved, allowed, choice, one) for one in (off if isinstance(off, list) else [off] * count)]

        def usual(model):
            listed.append(model)
            return [0.7, 0.95, 20]

        weights = types.SimpleNamespace(Chat=chat, load=lambda folder, fewer_bits: "a %s from %s" % (
            "copy" if fewer_bits else "model", folder), Stored=lambda folder, fewer_bits: types.SimpleNamespace(bits=3))
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number, bodies in enumerate(exchanges):
                paths.append([os.path.join(folder, "%d-%s" % (number, kind)) for kind in ("request", "response")])
                for path, body in zip(paths[-1], bodies):
                    with open(path, "wb") as handle:
                        handle.write(body)
            with mock.patch.dict(sys.modules, {"public_weights": weights}), contextlib.redirect_stdout(printed), \
                    mock.patch.object(check_receipt, "load_keys", lambda: KEYS), \
                    mock.patch.object(check_answer, "usual", usual), mock.patch.object(check_answer, "places_of", places), \
                    mock.patch.object(make_fingerprint, "downloaded", lambda ours, weights: "no weights"), \
                    mock.patch.object(make_fingerprint, "weights_of", lambda ours: "the weights"):
                try:
                    status = check_answer.main(["--request"] + [one[0] for one in paths] + ["--response"] + [
                        one[1] for one in paths][drop:] + list(more))
                except SystemExit as stopped:
                    status = str(stopped).replace(folder + os.sep, "")
        self.listed = listed
        return status, printed.getvalue(), judged

    def test_the_weights_get_every_token_and_the_settings_it_was_drawn_with(self):
        thought = "Blue light is scattered the most."
        for fields, drawn in (({"temperature": 0}, [0, 1, 1]), ({"temperature": 0, "top_p": 0.5, "top_k": 9}, [0, 1, 1]),
                              ({}, [0.7, 0.95, 20]), ({"stream": True}, [0.7, 0.95, 20]),
                              ({"temperature": 1.2, "top_p": 1, "top_k": 5, "stream": False}, [1.2, 1, 5]),
                              ({"stream": True, "stream_options": {"include_usage": True}, "seed": 1, "user": "me", "max_tokens": 900,
                                "logprobs": True, "n": 1, "presence_penalty": 0, "repetition_penalty": 1.0, "min_p": 0}, [0.7, 0.95, 20])):
            for reasoning, text, finish in (("", TEXT, "stop"), ("", TEXT, "length"), (thought, TEXT, "stop"), (thought, TEXT, "length"),
                                            (thought * 4, "", "length")):
                status, _, judged = self.check(kept(text, finish=finish, thought=reasoning, **fields))
                read = [ord(letter) for letter in "sBe brief.uWhy?"] + [2 + bool(reasoning)]
                written = [ord(letter) for letter in reasoning] + [1] * bool(reasoning and text) + [ord(letter) for letter in text] + [
                    0] * (finish == "stop")
                # A limit may have ended the reasoning, not the model: that place says nothing.
                places = [place for place in range(len(written)) if not (text and reasoning and place == len(reasoning))]
                self.assertEqual((status, judged), (0, [(read + written, len(read), places, drawn, [None] * len(places))]), (fields, finish))
                self.assertEqual(set(self.listed), set() if drawn[2] < 9 else {CHAT}, "asked only for what a request leaves out")

    def test_the_numbers_the_api_names_reach_the_weights_beside_their_tokens(self):
        thought, count = "It is a color.", len("It is a color.") + 1 + len(TEXT) + 1
        numbers = [-n / 100 for n in range(count)]
        without_the_end = numbers[:len(thought)] + numbers[len(thought) + 1:]
        for given, expected in ((numbers, without_the_end),
                                (numbers[2:], [None, None] + without_the_end[2:]),   # it leaves out what comes before the first word
                                (numbers[1:], [None] * (count - 1)), (numbers + [0], [None] * (count - 1)), ([], [None] * (count - 1)),
                                (numbers[:6], [None] * (count - 1)), (None, [None] * (count - 1))):
            for stream in (False, True):
                status, _, judged = self.check(kept(thought=thought, numbers=given, logprobs=True, stream=stream))
                self.assertEqual((status, judged[0][4]), (0, expected), (given and len(given), stream))
        # They count up to the first one that has another token's name. A part of a letter has no name of its own.
        letters = thought + chr(1) + TEXT + chr(0)
        for at, name, counts in ((40, "?", 40), (40, check_answer.BROKEN, count), (0, "?", 0)):
            _, _, judged = self.check(kept(thought=thought, numbers=numbers, names=letters[:at] + name + letters[at + 1:], logprobs=True))
            self.assertEqual(judged[0][4], [number if place < counts else None for place, number in enumerate(numbers) if place != len(thought)], at)

    def test_the_day_and_the_effort_reach_the_template(self):
        for fields, effort, limit in (({}, None, None), ({"reasoning_effort": "low"}, "low", None), ({"enable_thinking": False}, "none", None),
                                      ({"enable_thinking": True, "thinking_budget": 1024}, None, None),
                                      # How much a request allows matters only where it says nothing of reasoning.
                                      ({"max_tokens": 900}, None, 900), ({"max_completion_tokens": 300}, None, 300),
                                      ({"max_tokens": 900, "max_completion_tokens": 300}, None, 300),
                                      ({"max_tokens": 300, "reasoning_effort": "high"}, "high", None),
                                      ({"max_tokens": 300, "enable_thinking": True}, None, None)):
            self.assertEqual(self.check(kept(thought="So.", **fields))[0], 0)
            issued = json.loads(kept()[1])["receipt"]["issued_at"]
            self.assertEqual(Letters.asked, [(check_answer.datetime.datetime.fromtimestamp(
                issued, check_answer.datetime.timezone.utc).strftime("%Y-%m-%d"), effort, True, limit)])

    def test_the_verdict_and_what_is_printed(self):
        n, limit, few = len(TEXT) + 1, check_answer.LIMIT, check_answer.FEW
        many = few + 3 * (few / n) ** 0.5   # what chance may make of a count at the limit
        for numbers, status in ((dict(), 0), (dict(gap=limit * 0.99), 0), (dict(gap=limit * 1.01), 1), (dict(gap=9), 1),
                                (dict(gap=-limit * 0.99), 0), (dict(gap=-limit * 1.01), 1),   # written colder than was asked for
                                (dict(moved=n * (limit / 3.1) ** 2), 0), (dict(moved=n * (limit / 2.9) ** 2), 2),
                                (dict(gap=2 * limit, moved=n * (limit / 3.1) ** 2), 1), (dict(gap=2 * limit, moved=n * (limit / 2.9) ** 2), 2),
                                (dict(foreign=few * 0.99), 0), (dict(foreign=few * 1.01), 2), (dict(foreign=many * 0.99), 2), (dict(foreign=many * 1.01), 1),
                                (dict(foreign=-few * 0.99), 0), (dict(foreign=-few * 1.01), 2), (dict(foreign=-many * 1.01), 1),
                                (dict(gap=limit * 0.99, foreign=many * 1.01), 1), (dict(gap=limit * 1.01, foreign=few * 0.99), 1),
                                # Where the request's own settings allow such tokens, their number is off by chance too.
                                (dict(allowed=n * (few / 3.1) ** 2), 0), (dict(allowed=n * (few / 2.9) ** 2), 2),
                                (dict(foreign=many * 1.01, allowed=0.25), 2), (dict(foreign=few + 3 * (few / n + 0.25 / n) ** 0.5 + 0.001, allowed=0.25), 1)):
            got, printed, _ = self.check(kept(), **numbers)
            self.assertEqual((got, printed), (status, (
                "qwen3-5-4b against its public weights: %s\n  the weights leave a choice at %d of the %d tokens (needs %d)\n"
                "  average gap %.3f, chance up to %.3f (limit %.2f)\n  foreign tokens %.1f%% more than chance allows (limit %.0f%%)\n"
                "  the API's own probabilities not compared, they are there for 0 of these tokens (needs %d)\n"
                "  receipts: every answer signed by EmpirioLabs for qwen3-5-4b\n" % (
                    ("matches", "DOES NOT MATCH", "CANNOT TELL")[status], n, n, check_answer.ENOUGH, numbers.get("gap", 0),
                    3 * (numbers.get("moved", 0) / n) ** 0.5, limit, 100 * numbers.get("foreign", 0), 100 * few, check_answer.ENOUGH))), numbers)

    def test_answers_can_be_held_against_a_copy_in_fewer_bits(self):
        for gap, status, said in ((0, 0, "matches"), (1, 1, "DOES NOT MATCH")):
            got, printed, _ = self.check(kept(), gap=gap, more=["--fewer-bits"])
            self.assertEqual((got, printed.split("\n")[0]), (status, "qwen3-5-4b against its public weights rounded to 3 bits: " + said))

    def test_a_fingerprint_can_name_a_limit_of_its_own(self):
        self.limits["answer_gap"] = 0.4
        for gap, status in ((0.39, 0), (0.41, 1)):
            got, printed, _ = self.check(kept(), gap=gap)
            self.assertEqual((got, "(limit 0.40)" in printed), (status, True))
        self.limits["foreign_tokens"] = 0.07
        many = 0.07 + 3 * (0.07 / (len(TEXT) + 1)) ** 0.5
        for foreign, status in ((0.069, 0), (0.071, 2), (many * 0.99, 2), (many * 1.01, 1)):
            got, printed, _ = self.check(kept(), foreign=foreign)
            self.assertEqual((got, "(limit 7%)" in printed), (status, True))

    def test_the_apis_own_probabilities_have_to_be_those_of_the_weights(self):
        n = len(TEXT) + 1
        for off, status, said in (([OFF * 0.98] * n, 0, "4.4 points away at %d of these tokens, chance up to 0.0 (limit 4.5)" % n), ([OFF * 1.02] * n, 1, "4.6 points away"),
                                  ([1.0] * n, 1, "100.0 points away"), ([OFF - 0.01, OFF + 0.01] * (n // 2), 2, "4.5 points away"),   # chance could put it on either side
                                  ([0.0] * check_answer.ENOUGH + [math.nan] * (n - check_answer.ENOUGH), 0, "0.0 points away at 100 of"),
                                  ([1.0] * (check_answer.ENOUGH - 1) + [math.nan] * (n - check_answer.ENOUGH + 1), 0, "not compared, they are there for 99 of")):
            got, printed, _ = self.check(kept(), off=off)
            self.assertEqual((got, "\n  the API's own probabilities " + said in printed), (status, True), (off[:2], printed))
        self.assertEqual(self.check(kept(), off=[0.0] * n, gap=1.0)[0], 1, "and the other two count as before")
        self.assertEqual(self.check(kept(), off=[1.0] * n, choice=0.0)[0], 2, "only where the weights leave a choice")
        del self.limits["probability_gap"]
        got, printed, _ = self.check(kept(), off=[1.0] * n)
        self.assertEqual((got, "probabilities not compared, the model has no limit for them\n" in printed), (0, True))

    def test_places_where_any_model_writes_the_same_decide_nothing(self):
        status, printed, _ = self.check(kept(), choice=0.0)
        self.assertEqual((status, "CANNOT TELL\n  the weights leave a choice at 0 of" in printed), (2, True))
        few = check_answer.ENOUGH - 2
        self.assertEqual([self.check(kept(TEXT[:length]))[0] for length in (few, few + 1)], [2, 0])
        self.assertEqual(self.check(kept("", finish="length"))[0], 2, "an answer of no words says nothing")
        # One place where another token was written counts, however sure the weights are of theirs.
        said = check_answer.verdict([(0.0, 0.0, 0.0, 0.0, 1.0, math.nan)] * 100 + [(16.0, 1.0, 0.0, 0.0, 0.0, math.nan)], self.limits)
        self.assertEqual((said["result"], said["average"], said["foreign"], said["choices"], said["tokens"]), ("DOES NOT MATCH", 0.16, 0.01, 100, 101))
        # The API's own numbers are compared only where there is a choice, wherever else they are given.
        said = check_answer.verdict([(0.0, 0.0, 0.0, 0.0, 1.0, 0.01)] * 100 + [(0.0, 0.0, 0.0, 0.0, 0.0, 0.9)] * 50, self.limits)
        self.assertEqual((said["result"], said["numbers"], round(said["off"], 5)), ("matches", 100, 0.01))

    def test_short_answers_are_judged_together(self):
        two = [kept(TEXT[:60], finish="length", messages=[{"role": "system", "content": one}]) for one in "ab"]
        self.assertEqual([self.check(one)[0] for one in two], [2, 2])
        status, printed, judged = self.check(*two)
        self.assertEqual((status, "at 120 of the 120 tokens" in printed, len(judged)), (0, True, 2))
        again = kept(TEXT[:60], finish="length", messages=[{"role": "system", "content": "a"}], more={"id": "another"})
        for exchanges in ((two[0], two[0]), (two[0], two[1], again)):
            self.assertEqual(self.check(*exchanges), ("%d-response holds an answer that is already given" % (len(exchanges) - 1), "", []))

    def test_a_conversation_reaches_the_weights_as_the_model_read_it(self):
        def parts(*texts):
            return [{"type": "text", "text": text} for text in texts]
        long = {"role": "user", "content": parts(" a\n", "b ")}
        talk = [{"role": "user", "content": " Hi\n"}, {"role": "system", "content": "  Be brief.\n\n"}, {"role": "assistant", "content": "\nYes? "},
                {"role": "developer", "content": parts(" Be ", "  ", "kind.\n")}, {"role": "system", "content": " \n"}, long]
        read = [{"role": "system", "content": "Be brief.\n\nBe\nkind."}, talk[0], talk[2], long]
        self.assertEqual(check_answer.as_read(talk), read)
        status, _, judged = self.check(kept(messages=[talk[0], talk[1], talk[2]], counted_in=-4))
        self.assertEqual((status, "".join(map(chr, judged[0][0][:judged[0][1] - 1]))), (0, "sBe brief.u Hi\na\nYes? "))
        self.assertEqual(self.check(kept(top_p=None, tools=None, max_tokens=None))[0], 0, "null is as good as nothing")
        named = [dict(one, name=None, tool_calls=None) for one in TALK]
        self.assertEqual((check_answer.as_read(named), self.check(kept(messages=named))[0]), (TALK, 0))

    def test_what_cannot_be_checked_is_refused_before_the_weights_are_downloaded(self):
        picture = [{"role": "system", "content": "Hi"}, {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}]}]
        other = {"message": {"role": "assistant", "content": TEXT}, "finish_reason": "stop"}
        text, body = "the request needs a system message and nothing but text", "these are not the bodies of a chat completion"
        for changes, said in ((dict(response_format={}), "the request sets response_format"),
                              (dict(tools=[], stop=["."]), "the request sets stop, tools"),
                              (dict(presence_penalty=1, min_p=0.1, n=1), "the request sets min_p, presence_penalty"),
                              (dict(messages=[{"role": "user", "content": "Why?"}]), text), (dict(messages=picture), text),
                              (dict(messages=TALK + [{"role": "user", "content": [{"type": "text", "text": "a", "cache_control": {}}]}]), text),
                              (dict(messages=TALK + [{"role": "assistant", "content": ["a"]}]), body),
                              (dict(messages=TALK + [{"role": "user", "content": [{"type": "input_text", "text": "a"}]}]), text),
                              (dict(messages=TALK + [{"role": "assistant", "content": None}]), body), (dict(messages=[]), text),
                              (dict(messages=[{"role": "system", "content": " \n"}, TALK[1]]), text),
                              (dict(messages=[{"role": "system", "content": "Hi", "name": "x"}]), text),
                              (dict(finish="tool_calls"), "the answer ended with tool_calls"),
                              (dict(finish="tool_calls", stream=True), "the answer ended with tool_calls"),
                              (dict(finish=None), body), (dict(more={"usage": None}), body), (dict(more={"choices": []}), body),
                              (dict(more={"choices": [other, other]}), body)):
            self.assertEqual(self.check(kept(**changes)), ("0-response: " + said, "", []), changes)
        request, response = kept()
        for exchange, said in (((request, response.replace(b"blue", b"grey")), "the receipt is for another response"),
                               ((request + b" ", response), "the receipt is for another request"),
                               ((request, b"{}"), "the response carries no receipt")):
            self.assertEqual(self.check(kept("Another."), exchange), ("1-response: NOT VERIFIED, " + said, "", []))
        self.assertEqual(self.check(kept(), kept(model=OTHER)), (
            "this checks the answers of one model at a time, and these are from qwen3-5-4b and qwen3-5-9b", "", []))
        self.assertEqual(self.check(kept(), kept(), drop=1), ("give one response for each request", "", []))
        self.assertEqual(self.check(kept(model="aplomb-1")), ("aplomb-1 is not a chat model", "", []))
        self.assertEqual(self.check(kept(model="unknown")), ("unknown has no fingerprint here", "", []))

    def test_an_event_is_read_whether_or_not_a_space_follows_its_name(self):
        request, response = kept(stream=True)
        covered = response[:response.rindex(b": receipt ")].replace(b"data: {", b"data:{", 3).replace(b"\n\n", b"\r\n\n")
        signed = covered + b": receipt " + json.dumps(receipt_for(request, covered, model=CHAT)).encode() + b"\n\n"
        self.assertEqual(self.check((request, signed))[0], 0)

    def test_an_answer_signed_for_another_model_than_the_one_asked_does_not_match(self):
        self.assertEqual(self.check(kept(model=OTHER, signed=CHAT)), (
            "0-response: DOES NOT MATCH, the request asks for qwen3-5-9b and the receipt names qwen3-5-4b", "", []))

    def test_an_answer_the_api_counts_otherwise_is_not_judged(self):
        for exchange in (kept(counted=1), kept(None, counted=300), kept(counted_in=1), kept(counted_in=-1)):   # nothing is added to a prompt
            status, printed, judged = self.check(kept("Another."), exchange)
            self.assertRegex(status, r"^1-response: the API counted \d+ tokens in and \d+ out, and here they are \d+ and \d+$")
            self.assertEqual((printed, judged), ("", []))

    def test_an_answer_that_was_cut_off_may_miss_a_few_tokens_at_its_end(self):
        numbers = [-n / 100 for n in range(len(TEXT) + check_answer.CUT + 1)]
        for lost in range(-check_answer.CUT - 1, check_answer.CUT + 2):
            named = numbers[:len(TEXT) + lost]
            status, _, judged = self.check(kept(finish="length", counted=lost, numbers=named, names=(TEXT + "?" * 9)[:len(named)], logprobs=True))
            if abs(lost) > check_answer.CUT:
                self.assertRegex(status, "^0-response: the API counted")
                continue
            places = list(range(len(TEXT) - check_answer.CUT * bool(lost)))   # the last ones may be others than the model's
            self.assertEqual((status, judged[0][2], judged[0][4]), (0, places, numbers[:len(places)]), lost)
        for lost in (-1, 1):   # one that ended by itself misses none
            self.assertRegex(self.check(kept(counted=lost))[0], "^0-response: the API counted")
            thought, places = "Why.", list(range(5 + len(TEXT) - check_answer.CUT))   # what ended the reasoning never counts
            self.assertEqual(self.check(kept(finish="length", thought=thought, counted=lost))[2][0][2], places[:4] + places[5:])
        self.assertIn("may miss up to %d at its end" % check_answer.CUT, check_answer.__doc__)

    def test_a_word_is_split_as_the_api_names_it(self):
        # The API counts and names every letter here, and the tokenizer writes "th", "he" and "re" in one token each.
        for thought in ("", "So the threads are there."):
            for finish in ("stop", "length"):
                for unnamed in (0, 2):   # some models write two tokens first that the API does not name
                    text = "  " * (not thought) + TEXT   # spaces have no letters, and count all the same
                    letters = thought + chr(1) * bool(thought) + text + chr(0) * (finish == "stop")
                    numbers = [None] * unnamed + [-n / 100 for n in range(unnamed, len(letters))]
                    exchange = kept(text=text, thought=thought, finish=finish, numbers=numbers[unnamed:], logprobs=True)
                    status, _, judged = self.check(exchange, chat=Joined)
                    tokens, read, places, _, named = judged[0]
                    counted = [n for n in range(len(letters)) if n != len(thought) or not thought]
                    self.assertEqual((status, tokens[read:], places, named),
                                     (0, [ord(letter) for letter in letters], counted, [numbers[n] for n in counted]))
        # As many tokens can be other ones: "the" is "th" and "e" to the tokenizer, and here it was "t" and "he".
        names = ["t", "he"] * 60 + [chr(0)]
        exchange = kept(text="the" * 60, counted=len(names) - 181, numbers=[-1.0] * len(names), names=names, logprobs=True)
        status, _, judged = self.check(exchange, chat=Joined)
        self.assertEqual((status, judged[0][0][judged[0][1]:], judged[0][4]), (0, [ord("t"), 301] * 60 + [0], [-1.0] * len(names)))
        # Nothing changes where the names are those of the tokens already, or where there are none or too few.
        for text, numbers in (("Z" * 120, [-1.0] * 120), ("Z " * 60, [-1.0] * 120), (" " * 120, None), (" " * 120, [-1.0] * 50)):
            status, _, judged = self.check(kept(text=text, finish="length", numbers=numbers, logprobs=True), chat=Joined)
            self.assertEqual((status, judged[0][0][judged[0][1]:]), (0, [ord(letter) for letter in text]))
        # Spaces that the API left out where the reasoning ends come back, and are not judged: a limit may have set them.
        thought, text = "The threads", "there."
        names = thought + " \n" + chr(1) + "\n" + text + chr(0)
        exchange = kept(thought=thought, text=text, counted=3, numbers=[-1.0] * len(names), names=names, logprobs=True)
        status, _, judged = self.check(exchange, chat=Joined)
        self.assertEqual((status, judged[0][0][judged[0][1]:], judged[0][2]), (2, [ord(letter) for letter in names], [
            n for n in range(len(names)) if not len(thought) <= n < len(thought) + 4]))
        names = thought + chr(1) + " \n"   # and so are those it wrote after it, also when a limit cut it off there
        exchange = kept(thought=thought, text=" ", finish="length", counted=1, numbers=[-1.0] * len(names), names=names, logprobs=True)
        status, _, judged = self.check(exchange, chat=Joined)
        self.assertEqual((status, judged[0][0][judged[0][1]:]), (2, [ord(letter) for letter in names]))
        self.assertEqual(judged[0][2], list(range(len(thought))))
        names = "x" * 120 + " \n"   # and so do those at the end of an answer that its limit cut off
        exchange = kept(text="x" * 120, finish="length", counted=2, numbers=[-1.0] * 122, names=names, logprobs=True)
        status, _, judged = self.check(exchange, chat=Joined)
        self.assertEqual((status, judged[0][0][judged[0][1]:], judged[0][4]), (0, [ord(letter) for letter in names], [-1.0] * 122))
        joined = len(Joined.tokens(Joined, TEXT))
        for names in (None, "x" + TEXT[1:] + chr(0), [TEXT[:3], *TEXT[3:], chr(0)]):   # it names none, others, or three letters in one
            exchange = kept() if names is None else kept(
                numbers=[-1.0] * len(names), names=names, counted=len(names) - len(TEXT) - 1, logprobs=True)
            self.assertEqual(self.check(exchange, chat=Joined)[0], "0-response: the API counted 16 tokens in and %d out, and here they are 16 and %d" % (
                len(names or TEXT + " "), joined + 1))

    def test_a_part_of_a_letter_has_no_name_of_its_own(self):
        text = "the café " * 20   # the tokenizer writes 9 tokens for each: "th" and "e" are two of them, and so are the parts of "é"
        usual, own = [name for _ in range(20) for name in ("th", "e", " ", "c", "a", "f", None, None, " ")], [*Joined.tokens(Joined, text), 0]
        by_letter = [name for _ in range(20) for name in ("t", "he", " ", "c", "a", "f", None, None, " ")]
        # Its parts have empty names and the last one is named as the letter, or each is named as nothing in particular.
        for parts in (("", "é"), (check_answer.BROKEN, check_answer.BROKEN)):
            def named(names):
                return [name if name is not None else parts[names[n - 1] is None] for n, name in enumerate(names)] + [chr(0)]
            numbers = [-n / 100 for n in range(181)]
            for names in (named(usual), named(by_letter)):
                exchange = kept(text=text, numbers=numbers, names=names, logprobs=True)
                status, _, judged = self.check(exchange, chat=Joined)
                tokens, read, places, _, got = judged[0]
                self.assertEqual((status, places, got), (0, list(range(181)), numbers), (parts, names[:9]))
                self.assertEqual(tokens[read:], own if names[0] == "th" else [
                    token for _ in range(20) for token in (ord("t"), 301, 32, 99, 97, 102, 303, 304, 32)] + [0])
        # Every other name has to fit, before such a letter and after it.
        for at in (5, 8, 180):
            for name in ("?", ""):
                names = named(usual)
                names[at] = name
                _, _, judged = self.check(kept(text=text, numbers=numbers, names=names, logprobs=True), chat=Joined)
                self.assertEqual(judged[0][4], numbers[:at] + [None] * (181 - at), (at, name))
        # A limit can cut an answer off inside a letter: the API counts and names the part, and its text leaves it out.
        names = named(usual)[:180] + [""]
        for finish, said in (("length", 0), ("stop", "0-response: the API counted 16 tokens in and 182 out, and here they are 16 and 181")):
            exchange = kept(text=text, finish=finish, numbers=numbers[:180] + [-9.0], names=names, counted=1, logprobs=True)
            status, _, judged = self.check(exchange, chat=Joined)
            self.assertEqual(status, said)
            if status == 0:
                self.assertEqual((judged[0][0][judged[0][1]:], judged[0][4]), (own[:180], numbers[:180 - check_answer.CUT]))

    def test_a_part_of_a_letter_is_found_however_the_words_around_it_are_split(self):
        t, h = ord("t"), ord("h")
        for word, names, tokens in (("thé ", ["t", "h", None, None, " "], [t, h, 303, 304, 32]),
                                    ("thé ", ["t", "h", None, None, "\n"], [t, h, 303, 304, 10]),   # another space than the text has
                                    ("thereé ", ["th", "ere", None, None, " "], [300, 306, 303, 304, 32])):
            for parts in (("", "é"), (check_answer.BROKEN, check_answer.BROKEN)):
                so = [name or parts[names[n - 1] is None] for n, name in enumerate(names)] * 30
                exchange = kept(text=word * 30, finish="length", numbers=[-1.0] * 150, names=so, counted=150 - len(word * 30), logprobs=True)
                status, _, judged = self.check(exchange, chat=Joined)
                self.assertEqual((status, judged[0][0][judged[0][1]:], judged[0][4]), (0, tokens * 30, [-1.0] * 150), (parts, names))
        # In more or fewer parts than the tokenizer writes it, or in the middle of a word that is split otherwise, nobody can know them.
        for parts in ([check_answer.BROKEN] * 3, ["", "", "é"], ["é"], [check_answer.BROKEN]):
            names = [*"x" * 100, *parts, *"x" * 100, chr(0)]
            exchange = kept(text="x" * 100 + "é" + "x" * 100, counted=len(names) - 202, numbers=[-1.0] * len(names), names=names, logprobs=True)
            self.assertEqual(self.check(exchange, chat=Joined)[0],
                             "0-response: the API counted 16 tokens in and %d out, and here they are 16 and 203" % len(names))

    def test_what_a_request_leaves_out_is_read_from_the_list_of_models(self):
        listed = {"data": [{"id": OTHER, "supported_parameters": []}, {"id": CHAT, "supported_parameters": [
            {"name": "temperature", "default": 0.7}, {"name": "stop"}, {"name": "top_p", "default": 0.95}, {"name": "top_k", "default": 20}]}]}
        with mock.patch.object(check_receipt, "response_to", lambda request, timeout: contextlib.nullcontext(
                io.BytesIO(json.dumps(listed).encode()))):
            check_answer.usual.cache_clear()
            self.assertEqual(check_answer.usual(CHAT), [0.7, 0.95, 20])
            check_answer.usual.cache_clear()


if __name__ == "__main__":
    unittest.main()
