"""Read what GitHub signed for a program of this repository that runs there every day.

privacy_test.py and daily_check.py each run once a day from a workflow of their own, and GitHub signs every result as
an artifact attestation, which names the commit that ran. `gh attestation verify` checks the signatures (README.md has
the commands). From what it printed, this gives each result with the code it came from, the days without a result, and
the runs without one: a run is also signed when it starts, and every signature is in Sigstore's public log, where nobody
can delete it. So a result that was deleted on GitHub, or a run that was stopped before its result, still shows.

Python 3.9 or later, standard library only.
"""
import base64
import datetime
import hashlib
import http.client
import json
import re
import subprocess
import urllib.request

import check_receipt

RUNS = "https://github.com/EmpirioLabs-AI/verifiable-inference/actions/runs/"
LOG = "https://rekor.sigstore.dev/api/v1"
MOST_ENTRIES = 20000   # that are read of the log: anyone can sign the same file, and a run adds two
RUN_FIELD = bytes.fromhex("060a2b0601040183bf300115")   # OID 1.3.6.1.4.1.57264.1.21, the run a certificate was made for

# The curve P-384 (FIPS 186-5): its field, its order and its base point.
P = 2 ** 384 - 2 ** 128 - 2 ** 96 + 2 ** 32 - 1
N = int("ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973", 16)
BASE = (int("aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7", 16),
        int("3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f", 16))
# The key of Sigstore's certificate authority, "sigstore-intermediate" in what `gh attestation trusted-root` prints.
AUTHORITY = (int("f11552ff2b07f8d3afb836723c866d8a581417d3656ab62901df473f5bc1047d54e4257becb492eecd19887e2713b1ef", 16),
             int("ee9b52e8bbef47f49393bf7c2d580cccb949e077887c5ded1d269ec4b718a52012af5912d0dfd1801273ffd8d60a25e7", 16))


def utc_today():
    return datetime.datetime.now(datetime.timezone.utc).date()


def _ask_log(path, question):
    request = urllib.request.Request(LOG + path, data=json.dumps(question).encode("ascii"), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _certificate(verifier):
    """The certificate a log entry holds, or b""."""
    pem = re.search(b"-----BEGIN CERTIFICATE-----(.+?)-----END", base64.b64decode(verifier), re.S)
    return base64.b64decode(pem.group(1)) if pem else b""


def _values(der):
    """The values that follow each other in DER, as [(the whole value, what it holds)]."""
    values = []
    while der:
        size, start = der[1], 2
        if size > 127:
            start = size - 126
            size = int.from_bytes(der[2:start], "big")
        values.append((der[:start + size], der[start:start + size]))
        der = der[start + size:]
    return values


def _run_of(certificate):
    """The page of the GitHub run a certificate was made for, or ""."""
    try:
        fields = _values(_values(_values(certificate)[0][1])[0][1])
        extensions = [held for whole, held in fields if whole[0] == 0xa3][0]
        for _, extension in _values(_values(extensions)[0][1]):
            parts = _values(extension)
            if parts[0][0] == RUN_FIELD:
                return _values(parts[-1][1])[0][1].decode()
    except (IndexError, ValueError):
        pass
    return ""


def _sum(one, two):
    """The sum of two points of the curve, None being the point at infinity."""
    if one is None or two is None:
        return one or two
    if one[0] == two[0] and one != two:
        return None
    if one == two:
        slope = 3 * (one[0] * one[0] - 1) * pow(2 * one[1], -1, P)
    else:
        slope = (two[1] - one[1]) * pow(two[0] - one[0], -1, P)
    x = (slope * slope - one[0] - two[0]) % P
    return x, (slope * (one[0] - x) - one[1]) % P


def _times(number, point):
    total = None
    while number:
        if number & 1:
            total = _sum(total, point)
        point, number = _sum(point, point), number >> 1
    return total


def _from_sigstore(certificate):
    """Whether Sigstore's certificate authority signed a certificate (ECDSA with SHA-384)."""
    try:
        (signed, _), _, (_, signature) = _values(_values(certificate)[0][1])
        r, s = (int.from_bytes(number, "big") for _, number in _values(_values(signature[1:])[0][1]))
    except (IndexError, ValueError):
        return False
    if not (0 < r < N and 0 < s < N):
        return False
    digest, back = int.from_bytes(hashlib.sha384(signed).digest(), "big"), pow(s, -1, N)
    point = _sum(_times(digest * back % N, BASE), _times(r * back % N, AUTHORITY))
    return point is not None and point[0] % N == r


class Daily:
    """One such program. `workflow` runs it, `signed_file` is the SHA-256 of the file its results are signed for, and
    `first_day` is the first day that must have a result. A run executes and reads nothing in the files `no_part` names.
    A file added later to a folder `grows` names changes nothing about the runs before it."""

    def __init__(self, workflow, signed_file, first_day, no_part, grows=()):
        self.workflow, self.signed_file, self.first_day = workflow, signed_file, first_day
        self.no_part, self.grows = tuple(no_part), tuple(grows)

    def changed_since(self, commit):
        """The files here that differ from `commit`, of those a run uses. None when git cannot tell."""
        try:
            done = subprocess.run(["git", "-C", check_receipt.HERE, "diff", "--name-status", "--no-renames", commit,
                                   "--"], capture_output=True, text=True)
        except OSError:
            return None
        if done.returncode:
            return None
        files = [line.split("\t", 1) for line in done.stdout.splitlines()]
        return [name for how, name in files if name == self.workflow or not (
            name.startswith(self.no_part) or how == "A" and name.startswith(self.grows))]

    def ran(self, certificate):
        """Which code gave a result, from the certificate its signature came with."""
        commit = certificate["sourceRepositoryDigest"]
        changed = self.changed_since(commit)
        if certificate["buildSignerDigest"] != commit:
            said = "NOT the same code as here: its workflow is from commit " + certificate["buildSignerDigest"]
        elif changed is None:
            said = "to compare its code with this code, run `report` in a git clone that holds it"
        elif changed:
            said = "NOT the same code as here: " + ", ".join(changed)
        else:
            said = "the same code as here"
        return ["  commit %s, %s" % (commit, said), "  " + certificate["runInvocationURI"]]

    def days_without(self, results):
        """Every day from the first day to yesterday that has no result."""
        days = set(result["date"] for result in results)
        every = [(self.first_day + datetime.timedelta(days=n)).isoformat()
                 for n in range((utc_today() - self.first_day).days)]
        return [day for day in every if day not in days]

    def logged_runs(self):
        """{the page of a run of this repository: the certificates of its signatures}, from Sigstore's public log.
        Anyone can sign the same file and write any run into a certificate of their own, and the log takes that too."""
        names, runs = sorted(set(_ask_log("/index/retrieve", {"hash": self.signed_file}))), {}
        if len(names) > MOST_ENTRIES:
            raise ValueError("too many entries")
        for start in range(0, len(names), 10):   # the log gives ten at a time
            for entries in _ask_log("/log/entries/retrieve", {"entryUUIDs": names[start:start + 10]}):
                for entry in entries.values():
                    spec = json.loads(base64.b64decode(entry["body"]))["spec"]
                    for certificate in (_certificate(one["verifier"]) for one in spec.get("signatures") or []):
                        runs.setdefault(_run_of(certificate), []).append(certificate)
        return dict((run, found) for run, found in runs.items() if run.startswith(RUNS))

    def missing(self, signed):
        """What is not among `signed`: days without a result, and runs that only Sigstore's log still names."""
        days = "days without a result: %s" % (", ".join(self.days_without([result for result, _ in signed])) or "none")
        here = set(certificate["runInvocationURI"] for _, certificate in signed)
        try:
            logged = self.logged_runs()
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
            return [days, "runs without a result here: not known, Sigstore's public log could not be read"]
        gone = sorted(run for run in logged if run not in here and any(map(_from_sigstore, logged[run])))
        return [days, "runs without a result here: %s (Sigstore's public log has %d of the %d above)" % (
            ", ".join(gone) or "none", len(here.intersection(logged)), len(here))]


def read(path):
    """[(result, certificate)], oldest first, from what `gh attestation verify --format json` printed. A result's date
    is the day its signature was logged. A result as a program wrote it, not signed yet, comes back with None."""
    with open(path, "rb") as handle:
        said = json.loads(handle.read())
    if isinstance(said, dict):
        return [(said, None)]
    results = []
    for one in (attestation["verificationResult"] for attestation in said):
        logged = min(datetime.datetime.fromisoformat(re.sub(r"\.[0-9]+", "", stamp["timestamp"]).replace("Z", "+00:00"))
                     for stamp in one["verifiedTimestamps"])
        day = logged.astimezone(datetime.timezone.utc).date().isoformat()
        results.append((dict(one["statement"]["predicate"], date=day), one["signature"]["certificate"]))
    return sorted(results, key=lambda pair: (pair[0]["run"], pair[0]["attempt"]))
