"""Check answers you got from a chat model on EmpirioLabs AI against its public weights, after you got them.

    pip install -U torch transformers huggingface_hub safetensors          (Python 3.11 or later)
    python check_answer.py --request request.json --response response.json

check_model.py asks questions of its own. This checks an exchange you had anyway, long after it if you like: the body you
sent and the body you received, byte for byte. It checks the receipt, rebuilds every token the model read and wrote, its
reasoning included, and runs the model's public weights over them once (public_weights.py). Every chat model with a
fingerprint here can be checked without a graphics card, on 16 GB of memory for conversations of up to about 10,000 tokens.

Three numbers say how well an answer fits these weights. All are near 0 when they wrote it.

    The average gap     At every place the weights say how likely the token is that was written, and how likely a token is that
                        they would write there themselves: the most likely one at temperature 0, else one drawn at the
                        request's temperature, top_p and top_k. The gap is the difference of the two log-probabilities.
    Foreign tokens      The share of tokens that the weights had practically ruled out: those they find more likely hold 97%
                        of the chances already. Other weights write such tokens however carefully they are made to write.
                        What chance lets these weights write of them, at the request's own settings, is taken off.
    The API's numbers   Ask for them in the request ("logprobs": true) and the answer says how likely every token was. This is
                        how far these probabilities are from those that the weights give, on average, in points of 100. Nobody
                        can know them without running the model, and rounded weights change them, so this is the strictest of
                        the three. It is there for every model whose fingerprint has a limit for it (`probability_gap`).

What it needs
    The request has a system message and nothing but text: no pictures, tools, structured output, stop sequences or
    penalties. It can be a conversation, it can be streamed, and the model can reason. Where it names no temperature, top_p
    or top_k, this takes the ones that the API lists for the model now, so name them in a request that you want to check long
    after.
    A model reads the messages as you sent them, but for one thing: all system messages come first, as one, without the
    spaces at their ends.
    The API counts as many tokens as there are here. Only an answer that was cut off by its limit may miss up to 6 at its end,
    because it can end inside a letter or on the way from its reasoning to its text. Now and then a model writes in two tokens
    what its tokenizer writes in one, or ends its reasoning with spaces that the API leaves out. An answer with
    "logprobs": true names every token, so these are known.
    Only places where the weights leave a choice are counted: less than 99% sure of one token, and not about equally ready to
    write any of several. Elsewhere any model writes the same, or none is wrong. What was written there is judged all the same.
    Several answers of one model are judged together: --request a.json b.json --response c.json d.json

Verdict
    matches          every number is within its limit, on either side of 0, and chance did not put it there
    DOES NOT MATCH   one of them is not, and chance did not put it there
    CANNOT TELL      it could be chance: give it more answers
Exit status: 0 matches, 1 does not match or could not be checked, 2 cannot tell.

To see what this can tell, add --fewer-bits. It holds the same answers against a copy of the weights that is cheaper to run,
rounded to 4 bits, or to 3 where 4 are published. With the API's numbers in the answers, that copy does not match.
"""
import argparse
import bisect
import datetime
import functools
import itertools
import json
import math
import statistics
import sys
import urllib.request

import check_model
import check_receipt
import make_fingerprint

# The fields of a request that this can rebuild or that change nothing about what is written, and others with the one
# value that changes nothing.
READ = {"model", "messages", "temperature", "top_p", "top_k", "seed", "max_tokens", "max_completion_tokens", "stream",
        "stream_options", "reasoning_effort", "enable_thinking", "thinking_budget", "logprobs", "top_logprobs", "user"}
NEUTRAL = {"n": 1, "min_p": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}
DRAWN = ("temperature", "top_p", "top_k")
LIMIT = 0.15      # the largest average gap between the log-probabilities, where a fingerprint names no other (`answer_gap`)
FOREIGN = 0.97    # a token is foreign where those that are more likely have this share of the chances already,
COLDEST = 0.5     # at the request's temperature, or at this one where that is lower
FEW = 0.02        # the largest share of foreign tokens, where a fingerprint names no other (`foreign_tokens`)
ENOUGH = 100      # the fewest places that decide
EVEN = 0.15       # tokens are about equally likely where their log-probabilities differ by less than this (standard deviation)
SURE = 3          # how many standard errors chance may put a number off
CUT = 6           # how many tokens an answer may miss at its end where its limit cut it off: in a letter, or on the way to its text
BROKEN = "\ufffd"  # what stands for a token that is only a part of a letter


class Unusable(ValueError):
    """An exchange that cannot be checked, and why."""


def as_read(messages):
    """The messages of a request as the model reads them: what every system message says comes first, in one, without the
    spaces at its ends. None where they hold anything but text, or no such message says a word."""
    system, others = [], []
    for one in messages:
        one = dict((name, value) for name, value in one.items() if value is not None)   # as good as not there
        texts = [one["content"]] if isinstance(one["content"], str) else [
            part.get("text") if part == {"type": "text", "text": part.get("text")} else None for part in one["content"]]
        if set(one) != {"role", "content"} or not all(isinstance(text, str) for text in texts):
            return None
        if one["role"] in ("system", "developer"):
            system.append("\n".join(text.strip() for text in texts if text.strip()))
        else:
            others.append(one)
    system = "\n\n".join(filter(None, system))
    return [{"role": "system", "content": system}] + others if system else None


def exchange(request, response, keys):
    """What a kept request and response hold, once the receipt is checked. Raises Unusable when that is not all the model
    read and wrote."""
    good, said = check_receipt.check(request, response, keys)
    if not good:
        raise Unusable("NOT VERIFIED, " + said)
    try:
        request = dict((name, value) for name, value in json.loads(request).items() if value is not None)
        events = [line[5:].strip() for line in response.decode("utf-8").split("\n") if line.startswith("data:")]
        parts = [json.loads(one) for one in events if one != "[DONE]"] if request.get("stream") else [json.loads(response)]
        choices = [choice for part in parts for choice in part["choices"]]
        reasoning, text = ("".join(choice.get("delta", choice.get("message")).get(name) or "" for choice in choices)
                           for name in ("reasoning_content", "content"))
        (end,) = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
        usage, messages = [part["usage"] for part in parts if part.get("usage")][-1], as_read(request["messages"])
        others = sorted(name for name in request if name not in READ and request[name] != NEUTRAL.get(name, request))
        limits = [request[name] for name in ("max_tokens", "max_completion_tokens") if name in request]
        asked_to_reason = "reasoning_effort" in request or "enable_thinking" in request
        why = ("the request sets " + ", ".join(others) if others else
               "the request needs a system message and nothing but text" if not messages else
               "the answer ended with %s" % end if end not in ("stop", "length") else
               "DOES NOT MATCH, the request asks for %s and the receipt names %s" % (request["model"], said["model"])
               if request["model"] != said["model"] else None)
        one = {"model": said["model"], "messages": messages, "reasoning": reasoning, "text": text, "ended": end == "stop",
               "effort": "none" if request.get("enable_thinking") is False else request.get("reasoning_effort"),
               "limit": min(limits) if limits and not asked_to_reason else None,
               "day": datetime.datetime.fromtimestamp(said["issued_at"], datetime.timezone.utc).date().isoformat(),
               "drawn": [request.get(name) for name in DRAWN],
               "numbers": [[token["token"], float(token["logprob"])] for choice in choices
                           for token in (choice.get("logprobs") or {}).get("content") or []],
               "counted": [usage["prompt_tokens"], usage["completion_tokens"]]}
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise Unusable("these are not the bodies of a chat completion")
    if why:
        raise Unusable(why)
    return one


@functools.lru_cache(maxsize=None)
def usual(model):
    """The temperature, top_p and top_k a model is run with where a request names none, as the API lists them."""
    request = urllib.request.Request(check_receipt.API + "/models", headers={"User-Agent": check_receipt.USER_AGENT})
    with check_receipt.response_to(request, 60) as response:
        (listed,) = [one for one in json.loads(response.read())["data"] if one["id"] == model]
    defaults = dict((one["name"], one.get("default")) for one in listed["supported_parameters"])
    return [defaults[name] for name in DRAWN]


def letters(text):
    return "".join(text.split())


def can_be(name, chat, token):
    """Whether the API can have named a token so. One that is only a part of a letter has no name of its own."""
    word = chat.text([token])
    return name == word or BROKEN in name + word


def as_named(chat, written, ends, names):
    """An answer's tokens, and the places that end its reasoning, as the API names them: a model can write in two tokens what
    its tokenizer writes in one, and the API leaves out the spaces at the end of a reasoning. As they were where the names
    don't spell the same."""
    words = [letters(chat.text([token])) for token in written]
    starts = list(itertools.accumulate(map(len, words), initial=0))   # how many letters come before each token
    tokens, before, spelled, place = [], [0], "", 0
    for name in names:
        while place < len(written) and starts[place] < len(spelled):   # `written` goes on where the names are now
            place += 1
        if place < len(written) and starts[place] == len(spelled) and (
                BROKEN in words[place] or name == chat.text([written[place]])):   # a part of a letter has no name of its own
            some, word, place = [written[place]], words[place], place + 1
        else:
            some, word = chat.tokens(name), letters(name)
        if len(some) != 1:
            break
        tokens += some
        spelled += word
        before.append(len(spelled))
    if spelled != "".join(words):
        return written, ends
    if ends:
        ends = range(bisect.bisect_left(before, starts[ends.start]), bisect.bisect_right(before, starts[ends.stop]) - 1)
    return tokens, ends


def rebuilt(chat, one):
    """(the tokens the model read and wrote, how many it read, the places among those written that count, what each of
    these was drawn with, the log-probability that the API names for each)."""
    read = chat.prompt(one["messages"], one["day"], one["effort"], bool(one["reasoning"]), one["limit"])
    written, ends = chat.answer(one["reasoning"], one["text"], one["ended"])
    counted_in, counted_out = one["counted"]
    # The API leaves out what a model writes before its first word. Its numbers count up to where it names another token.
    unnamed = counted_out - len(one["numbers"])
    named = one["numbers"] if unnamed in (0, len(chat.before_the_first_token())) else []
    if named:
        rest, ends = as_named(chat, written[unnamed:], range(ends.start - unnamed, ends.stop - unnamed), [word for word, _ in named])
        written, ends = written[:unnamed] + rest, range(ends.start + unnamed, ends.stop + unnamed)
    cut = 0 if len(written) == counted_out else CUT
    if len(read) != counted_in or abs(len(written) - counted_out) > cut or cut and one["ended"]:
        raise Unusable("the API counted %d tokens in and %d out, and here they are %d and %d" % (
            counted_in, counted_out, len(read), len(written)))
    drawn = [0, 1, 1] if one["drawn"][0] == 0 else [   # the most likely token, whatever the others say
        usual(one["model"])[n] if value is None else value for n, value in enumerate(one["drawn"])]
    numbers = [None] * len(written)
    for place, (word, number) in enumerate(named[:len(written) - unnamed], unnamed):
        if not can_be(word, chat, written[place]):
            break
        numbers[place] = number
    # A limit on the length of the reasoning may have ended it, not the model. The last tokens before a cut may be others.
    places = [place for place in range(len(written) - cut) if place not in ends]
    return read + written, len(read), places, drawn, [numbers[place] for place in places]


def judged(likely, written, drawn, numbers):
    """For some places, with the log-probability of every token at each: how much likelier a token is that the weights would
    write there than the one that was written; whether that one is foreign to them (1 or 0), less the chance that they write
    a foreign one there themselves; how much chance moves the first and the second (their variances); whether they leave a
    choice there (1 or 0); and how far the probability that the API names for the written token is from theirs (nan where it
    names none)."""
    import torch

    temperature, top_p, top_k = drawn.unbind(dim=1)
    top_k = torch.where(top_k < 1, likely.shape[1], top_k)   # 0 and -1 stand for all
    best = likely.topk(min(int(top_k.max()), likely.shape[1])).values
    shares = torch.softmax(best / temperature.clamp(min=1e-4)[:, None], dim=1)   # at temperature 0 the first has it all
    shares = shares * (torch.arange(best.shape[1]) < top_k[:, None])
    shares = shares / shares.sum(dim=1, keepdim=True)
    shares = shares * (shares.cumsum(dim=1) - shares < top_p.clamp(min=1e-6)[:, None])   # the first always counts
    shares = shares / shares.sum(dim=1, keepdim=True)
    expected = (shares * best).sum(dim=1)
    moved = (shares * (best - expected[:, None]) ** 2).sum(dim=1)

    warm = likely / temperature.clamp(min=COLDEST)[:, None]
    whole, wrote = warm.logsumexp(dim=1, keepdim=True), likely.gather(1, written[:, None])
    foreign = ((warm - whole).exp() * (likely > wrote)).sum(dim=1) >= FOREIGN
    each = (best / temperature.clamp(min=COLDEST)[:, None] - whole).exp()
    before = (each.cumsum(dim=1) - each).gather(1, torch.searchsorted(-best, -best))   # equally likely ones have the same before them
    allowed = (shares * (before >= FOREIGN)).sum(dim=1)

    sure = likely.exp()
    apart = (sure * (likely - (sure * likely).sum(dim=1, keepdim=True)) ** 2).sum(dim=1) ** 0.5
    choice = (best[:, 0] < check_model.NEAR_CERTAIN) & (apart >= EVEN)
    off = (numbers.exp() - wrote[:, 0].exp()).abs()
    return torch.stack([expected - wrote[:, 0], foreign.float() - allowed, moved, allowed * (1 - allowed), choice.float(), off],
                       dim=1).tolist()


def places_of(model, texts):
    """`judged` for every place that counts in some texts, each as `rebuilt` gives it."""
    import public_weights
    import torch

    texts = [one for one in texts if one[2]]   # an answer of no words has no places
    written = torch.tensor([tokens[read + place] for tokens, read, places, _, _ in texts for place in places])
    drawn = torch.tensor([one for _, _, places, one, _ in texts for _ in places], dtype=torch.float32)
    numbers = torch.tensor([math.nan if number is None else number for text in texts for number in text[4]], dtype=torch.float32)
    found = []
    for likely in public_weights.log_probabilities(model, [
            (tokens, [read - 1 + place for place in places]) for tokens, read, places, _, _ in texts]):
        for some in likely.split(64):   # few at a time, because each holds the whole vocabulary
            here = slice(len(found), len(found) + len(some))
            found += judged(some, written[here], drawn[here], numbers[here])
        print("  %d of %d tokens read" % (len(found), len(written)), flush=True)
    return found


def verdict(places, limits):
    """What the places of some answers say together, by the limits of the model's fingerprint."""
    limit, few, most_off = limits.get("answer_gap", LIMIT), limits.get("foreign_tokens", FEW), limits.get("probability_gap")
    average, foreign, moved, allowed, choices = (sum(place[n] for place in places) for n in range(5))
    count = max(1, choices)
    average, chance, foreign = average / count, SURE * moved ** 0.5 / count, foreign / count
    # A count at the limit is off by chance too, and so is that of the foreign tokens which the request's settings allow.
    many = few + SURE * (few * count + allowed) ** 0.5 / count
    wrong = abs(average) - chance > limit or abs(foreign) > many
    right = abs(average) + chance <= limit and abs(foreign) + SURE * allowed ** 0.5 / count <= few
    apart = [place[5] for place in places if place[4] and not math.isnan(place[5])] if most_off else []
    off = off_chance = None
    if len(apart) >= ENOUGH:
        off, off_chance = statistics.fmean(apart), SURE * statistics.stdev(apart) / len(apart) ** 0.5
        wrong, right = wrong or off - off_chance > most_off, right and off + off_chance <= most_off
    return {"result": "CANNOT TELL" if choices < ENOUGH else "DOES NOT MATCH" if wrong else "matches" if right else "CANNOT TELL",
            "tokens": len(places), "choices": int(choices), "average": average, "chance": chance, "limit": limit, "foreign": foreign,
            "foreign_limit": few, "numbers": len(apart), "off": off, "off_chance": off_chance, "off_limit": most_off}


def said_of(said):
    """The numbers of a verdict in words."""
    return ["average gap %.3f, chance up to %.3f (limit %.2f)" % (said["average"], said["chance"], said["limit"]),
            "foreign tokens %.1f%% more than chance allows (limit %.0f%%)" % (100 * said["foreign"], 100 * said["foreign_limit"]),
            "the API's own probabilities " + (
                "not compared, the model has no limit for them" if said["off_limit"] is None else
                "not compared, they are there for %d of these tokens (needs %d)" % (said["numbers"], ENOUGH) if said["off"] is None else
                "%.1f points away at %d of these tokens, chance up to %.1f (limit %.1f)" % (
                    100 * said["off"], said["numbers"], 100 * said["off_chance"], 100 * said["off_limit"]))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--request", nargs="+", required=True, help="the request bodies as you sent them")
    parser.add_argument("--response", nargs="+", required=True, help="the responses to them as you received them, in the same order")
    parser.add_argument("--fewer-bits", action="store_true", help="hold them against a copy of the weights in fewer bits instead")
    args = parser.parse_args(argv)
    if len(args.request) != len(args.response):
        raise SystemExit("give one response for each request")
    keys, exchanges = check_receipt.load_keys(), []
    for paths in zip(args.request, args.response):
        bodies = []
        for path in paths:
            with open(path, "rb") as handle:
                bodies.append(handle.read())
        try:
            one = exchange(*bodies, keys)
        except Unusable as error:
            raise SystemExit("%s: %s" % (paths[1], error))
        if one in exchanges:
            raise SystemExit("%s holds an answer that is already given" % paths[1])
        exchanges.append(one)
    names = sorted(set(one["model"] for one in exchanges))
    if len(names) > 1:
        raise SystemExit("this checks the answers of one model at a time, and these are from " + " and ".join(names))

    import public_weights

    ours, texts = make_fingerprint.published(names[0]), []
    if ours["kind"] != "chat-first-token":
        raise SystemExit("%s is not a chat model" % names[0])
    chat = public_weights.Chat(make_fingerprint.downloaded(ours, weights=False), ours["chat"])
    for one, path in zip(exchanges, args.response):
        try:
            texts.append(rebuilt(chat, one))
        except Unusable as error:
            raise SystemExit("%s: %s" % (path, error))
    folder = make_fingerprint.weights_of(ours)
    said = verdict(places_of(public_weights.load(folder, args.fewer_bits), texts), ours["limits"])
    print("%s against its public weights%s: %s" % (names[0], " rounded to %d bits" % public_weights.Stored(folder, True).bits
                                                  if args.fewer_bits else "", said["result"]))
    print("  the weights leave a choice at %d of the %d tokens (needs %d)" % (said["choices"], said["tokens"], ENOUGH))
    for line in said_of(said):
        print("  " + line)
    print("  receipts: every answer signed by EmpirioLabs for %s" % names[0])
    return {"matches": 0, "DOES NOT MATCH": 1, "CANNOT TELL": 2}[said["result"]]


if __name__ == "__main__":
    sys.exit(main())
