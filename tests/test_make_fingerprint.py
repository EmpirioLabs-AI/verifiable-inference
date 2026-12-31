"""Offline tests of making a published fingerprint again (make_fingerprint.py again) or with other questions (new), of
checking an answer that was kept (answer), and of the workflows that have GitHub make fingerprints. Nothing is downloaded and no model runs: the packages it needs are stand-ins here.
Run with: python -m unittest discover -s tests"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_model  # noqa: E402
import check_receipt  # noqa: E402
import check_transcription  # noqa: E402
import make_fingerprint  # noqa: E402
from test_check_receipt import KEYS, receipt_for  # noqa: E402

CHAT, SPEECH = "qwen3-5-4b", "whisper-large-v3-turbo"
# The version of each file that GitHub made again. A file that changes fails here: run .github/workflows/made-again.yml
# for it once it is on main, then change its line.
MADE_AGAIN = {
    "qwen3-5-4b": "b8949e1c5c14ab57f984c6c8a4ea9dafe76479c93df5281c4ae71f2654dbe2c6",
    "qwen3-5-9b": "06ed77d62e251e8a18d3ec27b3615634e1d6a54553547a3f43abd66a7ed0271b",
    "whisper-large-v3-turbo": "36240e092ec5cd605ced815c5fa423659f2c480eb16e202484604b76c8cf9940",
}


def text_of(*name):
    """A file as git stores it, whatever line endings a checkout gave it."""
    with open(os.path.join(ROOT, *name), encoding="utf-8") as handle:
        return handle.read()


def published(model):
    return json.loads(text_of("fingerprints", model + ".json"))


class Model:
    def eval(self):
        return self


class Made(unittest.TestCase):
    """`again` and `new` with stand-ins for the packages: what the weights answer is given by each test."""

    def again(self, ours, answers, files=None, command="again", questions=None):
        """(the exit status or what it stopped with, what it printed, the result it wrote or None, what it downloaded)"""
        asked, printed = [], io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            fingerprints, weights = os.path.join(folder, "fingerprints"), os.path.join(folder, "weights")
            os.makedirs(fingerprints)
            os.makedirs(weights)
            for name, content in (files or {"model.safetensors": b"weights"}).items():
                with open(os.path.join(weights, name), "wb") as handle:
                    handle.write(content)
            with open(os.path.join(fingerprints, ours["model"] + ".json"), "w", encoding="utf-8") as handle:
                json.dump(ours, handle)
            for clip in ours.get("clips", []):
                os.makedirs(os.path.dirname(os.path.join(fingerprints, clip["file"])), exist_ok=True)
                with open(os.path.join(ROOT, "fingerprints", clip["file"]), "rb") as source, \
                        open(os.path.join(fingerprints, clip["file"]), "wb") as copy:
                    copy.write(source.read())
            loads = types.SimpleNamespace(from_pretrained=lambda *_, **__: Model())
            config = types.SimpleNamespace(from_pretrained=lambda *_, **__: types.SimpleNamespace(architectures=["Net"]))
            packages = {
                "torch": types.SimpleNamespace(__version__="2"),
                "transformers": types.SimpleNamespace(__version__="5", AutoConfig=config, AutoTokenizer=loads, Net=loads),
                "huggingface_hub": types.SimpleNamespace(
                    snapshot_download=lambda *args, **kwargs: asked.append((args, kwargs)) or weights)}
            result, own = os.path.join(folder, "result.json"), ""
            if questions is not None:
                own = os.path.join(folder, "questions.json")
                with open(own, "w", encoding="utf-8") as handle:
                    json.dump(questions, handle)
            given = dict(zip([row["question"] for row in ours.get("rows", [])], answers))

            def length_of(_, question):
                return [0] * (7 + len(question) % 3)

            def run(_, tokenizer, same):
                lengths = {len(length_of(tokenizer, question)) for question in same}
                self.assertEqual((len(lengths), lengths & self.lengths), (1, set()))   # each length once, all of it together
                self.lengths |= lengths
                return [given[question] if command == "again" else {"question": question, "prompt_tokens": 9, "top": [["a", -0.5]]}
                        for question in same]

            self.lengths = set()
            with mock.patch.dict(sys.modules, packages), contextlib.redirect_stdout(printed), \
                    mock.patch.object(check_model, "FINGERPRINTS", fingerprints), \
                    mock.patch.object(make_fingerprint, "one_layer_at_a_time", lambda _: None), \
                    mock.patch.object(make_fingerprint, "prompt_of", length_of), \
                    mock.patch.object(make_fingerprint, "top_tokens", run), \
                    mock.patch.object(check_transcription, "reference", lambda *_: answers):
                try:
                    status = getattr(make_fingerprint, command)(argparse.Namespace(
                        model=ours["model"], result=result, out=result, questions=own))
                except SystemExit as stopped:
                    status = str(stopped)
            wrote = None
            if os.path.exists(result):
                with open(result, encoding="utf-8") as handle:
                    wrote = json.load(handle)
        return status, printed.getvalue(), wrote, asked

    def ours(self, model):
        return dict(published(model), weight_files_sha256={"model.safetensors": hashlib.sha256(b"weights").hexdigest()})

    def test_the_same_numbers_match_and_the_result_says_from_which_weights(self):
        for model, rows, said in ((CHAT, "rows", "the same most likely first token on 50 of 50 questions (needs 40), "
                                                 "typical gap 0.000 (limit 0.15)"),
                                  (SPEECH, "clips", "the same transcript on 12 of 12 clips, typical gaps 0.0000 and 0.0000")):
            ours = self.ours(model)
            status, printed, result, asked = self.again(ours, ours[rows])
            self.assertEqual(status, 0)
            self.assertRegex(printed, r"%s, made again in \d+ s: matches, " % re.escape(model))
            self.assertEqual(result, {
                "version": 1, "model": model, "matches": True, "compared": said, "weights": ours["weights"],
                "revision": ours["revision"], "weight_files_sha256": ours["weight_files_sha256"],
                "made_with": "transformers 5, torch 2, float32 on the CPU"})
            self.assertEqual([(args, kwargs["revision"]) for args, kwargs in asked], [((ours["weights"],), ours["revision"])])
            # Never code or a pickle from a repository.
            self.assertEqual(asked[0][1]["allow_patterns"], ["*.json", "*.jinja", "*.txt", "*.safetensors"])

    def test_other_numbers_do_not_match_and_fail(self):
        chat, speech = self.ours(CHAT), self.ours(SPEECH)
        other = [dict(row, top=[[token, value - 0.4] for token, value in row["top"]]) for row in chat["rows"]]
        status, printed, result, _ = self.again(chat, other)
        self.assertEqual((status, result["matches"]), (1, False))
        self.assertIn("DOES NOT MATCH", printed)
        status, _, result, _ = self.again(speech, [dict(clip, tokens=clip["tokens"][:-1]) for clip in speech["clips"]])
        self.assertEqual((status, result["matches"]), (1, False))
        self.assertIn("the same transcript on 0 of 12 clips", result["compared"])

    def test_other_weights_are_refused_before_anything_runs(self):
        ours = self.ours(CHAT)
        for files in ({"model.safetensors": b"other"}, {"model.safetensors": b"weights", "more.safetensors": b""}):
            status, _, result, _ = self.again(ours, [], files)
            self.assertIn("does not hold the weight files the fingerprint names", status)
            self.assertIsNone(result)

    def test_a_clip_that_is_not_the_published_one_is_refused(self):
        ours = self.ours(SPEECH)
        ours["clips"][3] = dict(ours["clips"][3], sha256="0" * 64)
        status, _, result, _ = self.again(ours, ours["clips"])
        self.assertIn("a clip here is not the one the fingerprint names", status)
        self.assertIsNone(result)

    def test_a_kind_it_cannot_make_is_refused_before_a_download(self):
        other = "other questions have limits for %s only" % " and ".join(make_fingerprint.NEW_FOR)
        for ours, command, said in ((dict(self.ours(CHAT), kind="image"), "again", "is a fingerprint of kind image"),
                                    (self.ours(SPEECH), "new", other), (dict(self.ours(CHAT), model="another"), "new", other)):
            status, _, result, asked = self.again(ours, [], command=command)
            self.assertIn(said, status)
            self.assertEqual((result, asked), (None, []))

    def test_a_fingerprint_with_new_questions_is_the_published_one_with_other_rows(self):
        ours, others = self.ours(CHAT), ("rows", "made_at", "limits")
        for questions in (None, ["Mine?", "And \u00fc?"]):
            status, printed, made, asked = self.again(ours, [], command="new", questions=questions)
            self.assertIsNone(status)
            self.assertEqual({k: v for k, v in made.items() if k not in others}, {k: v for k, v in ours.items() if k not in others})
            self.assertEqual((made["limits"], made["made_at"] > ours["made_at"]), ({"typical_gap": 0.3, "first_token": 0.6}, True))
            self.assertEqual([(args, kwargs["revision"]) for args, kwargs in asked], [((ours["weights"],), ours["revision"])])
            said = [row["question"] for row in made["rows"]]
            self.assertEqual(said if questions else len(set(said)), questions or make_fingerprint.NEW_QUESTIONS)
            self.assertEqual([one for one in said if one in printed], [])
        for questions in ([], "Mine?", {"a": 1}, [1], ["Mine?", None]):
            status, _, made, asked = self.again(ours, [], command="new", questions=questions)
            self.assertEqual((status, made, asked), ("--questions is a JSON list of questions", None, []))
        status, _, made, _ = self.again(ours, [], {"model.safetensors": b"other"}, command="new")
        self.assertIn("does not hold the weight files the fingerprint names", status)
        self.assertIsNone(made)

    def test_new_questions_are_drawn_anew_each_time(self):
        first, second = make_fingerprint.new_questions(), make_fingerprint.new_questions()
        self.assertEqual((len(set(first)), set(first) & set(second)), (make_fingerprint.NEW_QUESTIONS, set()))
        for question in first + second:
            self.assertRegex(question, r"^It is \d+:\d\d on a \w+day in \w+\. [A-Z][^{}]+$")
            self.assertNotRegex(question, r"\b[Aa] [aeiou]|\b[Aa]n [^aeiou]")
        for form in make_fingerprint.FORMS:   # how many questions a form can give, whatever moment it starts with
            many, slots = 24 * 60 * 7 * 12, re.findall(r"\{(\w+)\}", form)
            for n, kind in enumerate(slots):
                many *= len(make_fingerprint.WORDS[kind]) - slots[:n].count(kind)
            self.assertGreater(many, 10 ** 8, form)
        self.assertEqual([kind for kind, words in make_fingerprint.WORDS.items() if len(set(words)) != len(words)], [])


class Letters:
    """A stand-in for a tokenizer: a token for every letter, 0 for the end, 1 for the end of the reasoning, and before the
    answer ">", or "=>" where the model is told not to reason."""
    eos_token_id = 0

    @staticmethod
    def apply_chat_template(messages, **how):
        reasons = how.pop("enable_thinking")
        assert how == {"add_generation_prompt": True, "tokenize": False}, how
        return "".join(one["role"][0] + one["content"] for one in messages) + (">" if reasons else "=>")

    @staticmethod
    def encode(text, add_special_tokens):
        assert add_special_tokens is False
        return [ord(letter) for letter in text.replace("</think>", "\1")]


class Writer:
    """A stand-in for the public weights: after ">" they find the letters of `text` most likely, one after the other, and
    any other token `gap` less. They are 99.9% sure of a space and leave a choice everywhere else."""

    def __init__(self, text, gap):
        self.text, self.gap = Letters.encode(text, False) + [0], gap

    def model(self, input_ids):
        (ids,) = input_ids
        first = [None] * ids.index(ord(">")) + self.text + [None] * len(ids)
        return types.SimpleNamespace(last_hidden_state=Table([first[:len(ids)]]))

    def lm_head(self, places):
        assert len(places) <= 256, "a long answer must not take all the memory"
        return Table([Place(first, self.gap) for first in places])


class Table(list):
    def __getitem__(self, places):
        if not isinstance(places, tuple):
            return Table(list(self)[places]) if isinstance(places, slice) else list(self)[places]
        return Table(list(self)[places[0]][places[1]])

    def float(self):
        return self


class Place:
    def __init__(self, first, gap):
        self.first, self.gap, self.best = first, gap, -0.001 if first == ord(" ") else -0.5

    def max(self):
        return self.best

    def __getitem__(self, token):
        return self.best if token == self.first else self.best - self.gap


class AnyAnswer(unittest.TestCase):
    TEXT = ("It is blue because air scatters blue light more than red light, in every direction, all day long and everywhere. "
            "At sunset the light comes a longer way through the air, so that most of the blue is gone and the red is left.")
    CHOICES = len(TEXT.replace(" ", "")) + 1

    def kept(self, text=TEXT, finish="stop", counted=0, messages=None, model=CHAT, signed=None, more=(), thought="", **fields):
        """The two bodies of an exchange, signed; the API counts `counted` tokens more than there are."""
        messages = messages or [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Why?"}]
        request = json.dumps(dict({"model": model, "temperature": 0, "messages": messages}, **fields)).encode()
        prompt = "".join(str(one["role"][0]) + str(one["content"]) for one in messages) + (">" if thought else "=>")
        wrote = len(thought) + bool(thought and (text or finish == "stop")) + len(text or "") + (finish == "stop")
        usage = {"prompt_tokens": len(prompt), "completion_tokens": wrote + counted}
        if fields.get("stream"):
            events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}] + [
                {"choices": [{"index": 0, "delta": {"reasoning_content": one, "reasoning": one}, "finish_reason": None}]}
                for one in re.findall(".{1,9}", thought)] + [
                {"choices": [{"index": 0, "delta": {"content": text[n:n + 9]}, "finish_reason": None}]} for n in range(0, len(text), 9)] + [
                {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}, {"choices": [], "usage": usage}]
            body = b"".join(b"data: " + json.dumps(one).encode() + b"\n\n" for one in events) + b": keep-alive\n\ndata: [DONE]\n\n"
            return request, body + b": receipt " + json.dumps(receipt_for(request, body, model=signed or model)).encode() + b"\n\n"
        said = dict({"role": "assistant", "content": text}, **({"reasoning_content": thought, "reasoning": thought} if thought else {}))
        body = dict({"choices": [{"message": said, "finish_reason": finish}], "usage": usage}, **dict(more))
        body = json.dumps(body).encode()
        return request, body[:-1] + b',"receipt":' + json.dumps(receipt_for(request, body, model=signed or model)).encode() + b"}"

    def check(self, *kept, public=TEXT, gap=1.0, drop=0):
        """(the exit status or what it stopped with, what it printed, the models whose weights it went for)"""
        printed, asked = io.StringIO(), []
        ours = published(CHAT)
        letters = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda name, revision: (
            Letters if revision == published(CHAT if name == ours["weights"] else "qwen3-5-9b")["revision"] else None)))
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number, bodies in enumerate(kept):
                paths.append([os.path.join(folder, "%d-%s" % (number, kind)) for kind in ("request", "response")])
                for path, body in zip(paths[-1], bodies):
                    with open(path, "wb") as handle:
                        handle.write(body)
            torch = types.SimpleNamespace(tensor=lambda rows: rows, inference_mode=contextlib.nullcontext,
                                          log_softmax=lambda rows, dim: rows)
            with mock.patch.dict(sys.modules, {"torch": torch, "transformers": letters}), contextlib.redirect_stdout(printed), \
                    mock.patch.object(check_receipt, "load_keys", lambda: KEYS), \
                    mock.patch.object(make_fingerprint, "weights_of", lambda ours: asked.append(ours["model"]) or "folder"), \
                    mock.patch.object(make_fingerprint, "loaded", lambda folder: (Writer(public, gap), None)):
                try:
                    status = make_fingerprint.main(["answer", "--request"] + [one[0] for one in paths] + ["--response"] + [
                        one[1] for one in paths][drop:])
                except SystemExit as stopped:
                    status = str(stopped).replace(folder + os.sep, "")
        return status, printed.getvalue(), asked

    def test_an_answer_the_public_weights_write_matches_to_its_end(self):
        for fields in ({}, {"reasoning_effort": "none"}, {"stream": True}, {"stream": True, "stream_options": {"include_usage": True}}):
            for finish, ends in (("stop", 1), ("length", 0)):
                places, choices = len(self.TEXT) + ends, self.CHOICES - 1 + ends
                self.assertEqual(self.check(self.kept(finish=finish, **fields)), (
                    0, "  %d of %d tokens read\nqwen3-5-4b against its public weights: matches\n  the token written is the most "
                       "likely one at %d of %d places\n  the weights leave a choice at %d of them (needs %d)\n  average gap between "
                       "the log-probabilities there: 0.000 (limit %.2f)\n  receipts: every answer signed by EmpirioLabs for "
                       "qwen3-5-4b\n" % (places, places, places, places, choices, make_fingerprint.ENOUGH, make_fingerprint.ANSWER_GAP),
                    [CHAT]), (fields, finish))
        many = [{"role": "system", "content": "Hi"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"}]
        self.assertEqual(self.check(self.kept(messages=many, max_tokens=300, seed=1, user="me", top_p=1, stream=False))[0], 0)
        self.assertEqual(self.check(self.kept(model="qwen3-5-9b"))[::2], (0, ["qwen3-5-9b"]))
        self.assertEqual(self.check(self.kept(self.TEXT * 4), public=self.TEXT * 4)[0], 0, "a long one is read part by part")

    def test_the_reasoning_is_judged_like_the_answer_but_not_where_it_ends(self):
        thought = "Think: why is the sky blue? Blue light is scattered the most. That is it, and now I had better "
        for fields in ({}, {"stream": True}, {"reasoning_effort": "low", "enable_thinking": True, "thinking_budget": 1024}):
            for text, finish, ends in ((self.TEXT, "stop", 1), (self.TEXT, "length", 0), ("", "length", 0)):
                kept, wrote = self.kept(text, finish=finish, thought=thought + (self.TEXT if not text else ""), **fields), (
                    thought + self.TEXT if not text else thought + "~" + text)   # "~": the weights would have gone on
                status, printed, _ = self.check(kept, public=wrote, gap=99.0)
                places = len(thought + self.TEXT) + ends
                self.assertEqual((status, "at %d of %d places\n" % (places, places) in printed), (0, True), (fields, text, finish, printed))
                self.assertIn("  %d of %d tokens read\n" % ((places + bool(text),) * 2), printed)
        for wrong in ("~" * 20 + thought[20:] + "~" + self.TEXT, thought + "~" + "~" * 20 + self.TEXT[20:]):
            self.assertIn("DOES NOT MATCH", self.check(self.kept(thought=thought), public=wrong)[1])

    def test_an_answer_of_other_weights_does_not(self):
        limit, n = make_fingerprint.ANSWER_GAP, self.CHOICES
        for total in (0.5 * limit * n, 0.9 * limit * n, 1.1 * limit * n, 9 * limit * n):
            for wrong in (1, 20):   # one place far off counts as much as many that are a little off
                status, printed, _ = self.check(self.kept(), public="~" * wrong + self.TEXT[wrong:], gap=total / wrong)
                sure = self.TEXT[:wrong].count(" ")
                self.assertIn("the most likely one at %d of %d places\n" % (len(self.TEXT) + 1 - wrong, len(self.TEXT) + 1), printed)
                self.assertIn("log-probabilities there: %.3f (limit" % (total / (n + sure)), printed)
                self.assertEqual((status, "DOES NOT MATCH" in printed), ((1, True) if total / (n + sure) > limit else (0, False)))
        self.assertEqual(self.check(self.kept(), public=self.TEXT + " And more.", gap=100.0)[0], 1, "it ends too early")
        spaces = self.check(self.kept(), public=self.TEXT.replace("blue", " blu"), gap=9.0)
        self.assertIn("DOES NOT MATCH", spaces[1], "another token where the weights are sure of theirs")

    def test_places_where_any_model_writes_the_same_decide_nothing(self):
        copied = "a" + " " * 500
        status, printed, _ = self.check(self.kept(copied), public=copied)
        self.assertEqual((status, "against its public weights: CANNOT TELL\n" in printed), (1, True))
        self.assertIn("the most likely one at 502 of 502 places\n  the weights leave a choice at 2 of them (needs", printed)
        self.assertEqual(self.check(self.kept(copied), self.kept(), public=copied)[0], 1)

    def test_short_answers_say_something_only_together(self):
        most = make_fingerprint.ENOUGH - 1
        for text, public in ((self.TEXT[:most], self.TEXT), (self.TEXT[:most], "~" * most), ("", self.TEXT)):
            self.assertEqual(self.check(self.kept(text, finish="length"), public=public), (
                "CANNOT TELL from %d tokens: give it more answers of qwen3-5-4b" % len(text), "", []))
        status, printed, _ = self.check(self.kept(self.TEXT[:most + 5], finish="length"), public="~~" + self.TEXT[2:], gap=99.0)
        self.assertEqual((status, "CANNOT TELL" in printed, "DOES NOT" in printed), (1, True, False), "too few places with a choice")
        two = [self.kept(self.TEXT[:140], finish="length", messages=[{"role": "system", "content": one}]) for one in "ab"]
        status, printed, _ = self.check(*two)
        self.assertEqual((status, "at 280 of 280 places\n" in printed), (0, True))
        again = self.kept(self.TEXT[:140], finish="length", messages=[{"role": "system", "content": "a"}], more={"id": "another"})
        for kept in ((two[0], two[0]), (two[0], two[1], again)):
            self.assertEqual(self.check(*kept)[::2], ("%d-response holds an answer that is already given" % (len(kept) - 1), []))

    def test_what_cannot_be_checked_is_refused_before_the_weights_are_downloaded(self):
        picture = [{"role": "system", "content": "Hi"}, {"role": "user", "content": [{"type": "text", "text": "a"}]}]
        other = {"message": {"role": "assistant", "content": self.TEXT}, "finish_reason": "stop"}
        for changes in (dict(temperature=0.7), dict(temperature=None), dict(response_format={}), dict(tools=[]), dict(stop=["."]),
                        dict(presence_penalty=1), dict(messages=[{"role": "user", "content": "Why?"}]), dict(messages=picture),
                        dict(messages=[{"role": "system", "content": "Hi", "name": "x"}]), dict(finish="tool_calls"), dict(finish=None),
                        dict(more={"usage": None}), dict(more={"choices": []}), dict(more={"choices": [other, other]}),
                        dict(finish="tool_calls", stream=True)):
            status, _, asked = self.check(self.kept(**changes))
            self.assertEqual((status.split(":")[0], asked), ("0-response cannot be checked", []), changes)
        # An event is read whether or not a space follows its name, so none is left out unnoticed.
        request, response = self.kept(stream=True)
        covered = response[:response.rindex(b": receipt ")].replace(b"data: {", b"data:{", 3).replace(b"\n\n", b"\r\n\n")
        signed = covered + b": receipt " + json.dumps(receipt_for(request, covered, model=CHAT)).encode() + b"\n\n"
        self.assertEqual(self.check((request, signed))[0], 0)
        request, response = self.kept()
        for kept, said in ((((request, response.replace(b"blue", b"grey"))), "NOT VERIFIED: the receipt is for another response"),
                           ((request + b" ", response), "NOT VERIFIED: the receipt is for another request")):
            status, _, asked = self.check(self.kept("Another."), kept)
            self.assertIn(said, status)
            self.assertEqual(asked, [])
        for kept in ([self.kept(model="gemma-4-26b-a4b")], [self.kept(), self.kept(model="qwen3-5-9b")]):
            self.assertEqual(self.check(*kept)[::2], ("this checks the answers of one model at a time, qwen3-5-4b or qwen3-5-9b", []))
        self.assertEqual(self.check(self.kept(), self.kept(), drop=1)[::2], ("give one response for each request", []))

    def test_an_answer_signed_for_another_model_than_the_one_asked_does_not_match(self):
        self.assertEqual(self.check(self.kept(model="qwen3-5-9b", signed=CHAT)), (
            "0-response DOES NOT MATCH: the request asks for qwen3-5-9b, the receipt names qwen3-5-4b", "", []))

    def test_an_answer_the_api_counts_otherwise_is_not_judged(self):
        for kept in (self.kept(counted=1), self.kept(None, counted=300)):
            status, printed, asked = self.check(kept)
            self.assertTrue(status.startswith("an answer cannot be checked: the API counted "), status)
            self.assertEqual((printed, asked), ("", []))


class Weight:
    """A stand-in for a layer's weight: its numbers as they were read, or widened."""
    def __init__(self, data):
        self.data = data


class Numbers(str):
    def float(self):
        return Numbers(self + " in float32")


class Layer:
    def __init__(self, *weights):
        self.weights, self.before, self.after = [Weight(Numbers(one)) for one in weights], None, None

    def parameters(self, recurse=True):
        assert recurse is False
        return iter(self.weights)

    def register_forward_pre_hook(self, hook):
        self.before = hook

    def register_forward_hook(self, hook):
        self.after = hook


class OneLayer(unittest.TestCase):
    def test_a_layer_is_widened_while_it_runs_and_only_then(self):
        layers = [Layer(), Layer("a", "b"), Layer("c")]
        make_fingerprint.one_layer_at_a_time(types.SimpleNamespace(modules=lambda: iter(layers)))
        self.assertEqual((layers[0].before, layers[0].after), (None, None))
        layer = layers[1]
        for _ in range(2):   # the second question too
            layer.before(layer, ("input",))
            self.assertEqual([one.data for one in layer.weights], ["a in float32", "b in float32"])
            self.assertEqual([one.data for one in layers[2].weights], ["c"])
            self.assertIsNone(layer.after(layer, ("input",), "output"))
            self.assertEqual([one.data for one in layer.weights], ["a", "b"])


class MadeAgain(unittest.TestCase):
    def test_each_file_github_made_again_is_still_that_file(self):
        for model, digest in MADE_AGAIN.items():
            here = hashlib.sha256(text_of("fingerprints", model + ".json").encode("utf-8")).hexdigest()
            self.assertEqual(here, digest, "%s changed: run made-again.yml for it, then change its line here" % model)
            self.assertIn(published(model)["kind"], ("chat-first-token", check_transcription.KIND))

    def test_the_readme_names_them_and_the_command_that_checks_the_signature(self):
        readme = text_of("README.md")
        part = readme[readme.index("**Made again by GitHub.**"):]
        part = part[:part.index("\n**")]
        self.assertEqual(sorted(re.findall(r"`([a-z0-9-]+)`", part.split("\n\n")[0])), sorted(MADE_AGAIN))
        self.assertIn("""gh attestation verify fingerprints/qwen3-5-9b.json --repo EmpirioLabs-AI/verifiable-inference \\
  --cert-identity "https://github.com/EmpirioLabs-AI/verifiable-inference/.github/workflows/made-again.yml@refs/heads/main" \\
  --predicate-type "https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1" \\
  --deny-self-hosted-runners
""", part)

    def test_the_readme_says_what_the_check_of_any_answer_needs(self):
        readme = text_of("README.md")
        part = readme[readme.index("**Any answer you have.**"):]
        part = part[:part.index("\n**")]
        self.assertEqual(sorted(set(re.findall(r"`(qwen[a-z0-9-]+)`", part))), sorted(make_fingerprint.NEW_FOR))
        (command,) = [line.split()[1:] for line in part.splitlines() if line.startswith("python ")]
        with mock.patch.object(make_fingerprint, "answer", lambda args: [args.request, args.response]):
            self.assertEqual((command[0], make_fingerprint.main(command[1:])),
                             ("make_fingerprint.py", [["request.json"], ["response.json"]]))
        for said in ("The limit is %.2f." % make_fingerprint.ANSWER_GAP, "the program needs %d of them" % make_fingerprint.ENOUGH,
                     'needs a system message, `"temperature": 0` and nothing but text'):
            self.assertIn(said, part)
        self.assertIn("one chat model, %s, also matches its public weights on %d new questions" % (
            " or ".join("`%s`" % one for one in make_fingerprint.NEW_FOR), make_fingerprint.NEW_QUESTIONS), readme)

    def test_every_package_is_one_version_held_to_its_hash(self):
        lines = text_of("scripts", "made-again-packages.txt").splitlines()
        packages = [line for line in lines if not line.startswith("#")]
        self.assertTrue(packages)
        for line in packages:
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9][0-9a-z.+]* --hash=sha256:[0-9a-f]{64}$")

    @unittest.skipUnless(os.path.isdir(os.path.join(ROOT, ".github")), "a copy without the workflows")
    def test_the_workflow_signs_only_what_matched_and_keeps_the_packages_from_the_signature(self):
        workflow = text_of(".github", "workflows", "made-again.yml")
        names = re.split(r"(?m)^  (\w+):\n", workflow[workflow.index("\njobs:\n"):])
        jobs = dict(zip(names[1::2], names[2::2]))
        self.assertEqual(list(jobs), ["make", "sign"])
        self.assertEqual(re.findall(r"(?m)^          - (\S+)$", workflow[:workflow.index("\njobs:\n")]), sorted(MADE_AGAIN))
        self.assertNotIn("secrets.", workflow)
        self.assertIn("\npermissions: {}\n", workflow)
        self.assertNotIn("schedule:", workflow)
        self.assertNotIn("permissions:", jobs["make"])
        self.assertNotIn("uses:", jobs["make"])
        self.assertIn("github.ref == 'refs/heads/main'", jobs["make"])
        self.assertIn("--no-deps --only-binary :all: --require-hashes", jobs["make"])
        self.assertIn('make_fingerprint.py again --model "$MODEL" --result result.json\n', jobs["make"])
        self.assertNotIn("continue-on-error", workflow)
        self.assertNotIn("run:", jobs["sign"])
        self.assertIn("\n    needs: make\n", jobs["sign"])
        self.assertNotIn(" if:", jobs["sign"])   # it runs only when `make` ended well, which is when the two match
        for line in ("subject-name: fingerprints/${{ inputs.model }}.json", "subject-digest: sha256:${{ needs.make.outputs.sha256 }}",
                     "predicate-type: https://github.com/EmpirioLabs-AI/verifiable-inference/made-again/v1",
                     "predicate: ${{ needs.make.outputs.result }}"):
            self.assertIn("\n          %s\n" % line, jobs["sign"] + "\n")
        daily = text_of(".github", "workflows", "daily-check.yml")
        self.assertEqual(re.findall(r"uses: (\S+)", workflow), sorted(set(re.findall(r"uses: (\S+)", daily))))

    @unittest.skipUnless(os.path.isdir(os.path.join(ROOT, ".github")), "a copy without the workflows")
    def test_the_daily_job_that_works_out_new_answers_holds_nothing_and_is_not_told_the_live_ones(self):
        daily, again = text_of(".github", "workflows", "daily-check.yml"), text_of(".github", "workflows", "made-again.yml")
        names = re.split(r"(?m)^  (\w+):\n", daily[daily.index("\njobs:\n"):])
        jobs = dict(zip(names[1::2], names[2::2]))
        for word in ("secrets.", "permissions:", "uses:", "environment:", "continue-on-error"):
            self.assertNotIn(word, jobs["new"])
        self.assertEqual(re.findall(r"needs\.(\S+)", jobs["new"]), ["check.outputs.model", "check.outputs.questions"])
        install = again[again.index("      - name: Install the packages\n"):again.index("      - name: Make the")]
        self.assertIn(install, jobs["new"])
        self.assertIn("""
          printf %s "$QUESTIONS" > questions.json
          "$RUNNER_TEMP/packages/bin/python" make_fingerprint.py new --model "$MODEL" --questions questions.json --out new.json
          echo "new=$(cat new.json)" >> "$GITHUB_OUTPUT"
""", jobs["new"])
        # The model is drawn among the chat models GitHub made again, and nothing shows a question before it is asked.
        self.assertIn("""
        run: |
          model=$(shuf -n 1 -e %s)
          python3 daily_check.py run --new-for "$model" --questions questions.json --result result.json
          echo "model=$model" >> "$GITHUB_OUTPUT"
""" % " ".join(make_fingerprint.NEW_FOR), jobs["check"])
        self.assertEqual(set(make_fingerprint.NEW_FOR) - set(MADE_AGAIN), set(), "GitHub's server can run their weights")


if __name__ == "__main__":
    unittest.main()
