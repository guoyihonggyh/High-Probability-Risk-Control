"""Retrieve and prepare the published claim-score cache for Medical QA."""

import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


UPSTREAM = (
    "https://api.github.com/repos/samuelstanton/conformal-policy-control/"
    "contents/QA_expts/data/"
)
REVISION = "9c71e7ccc75ad8ab0a9d5ba86914bda51d89c516"
CHECKSUMS = {
    "medlfqa_dataset.pkl": "8b47b266869962ad1b4fb82575838b65184bc870fee8a4a65090bbe0b2253112",
    "medlfqa_frequencies.npz": "75c946c6772d18c650b4484bd743032f861a1af4819ded8014cbd5a3b7102857",
    "medlfqa_logprobs.npz": "032e80b7aa0c1c73343aec30aca91c128fa9a3fa076333a07a601ba3495b1bd7",
    "medlfqa_selfevals.npz": "58bc690d686c367019bb016b68723747f5a311b3d56f35249c8ee36a61b77878",
    "MedLFQAv2/healthsearch_qa.jsonl": "90951f6c01324c4943aa7ad7ae41899d77cf1bf8f876c1ab210a8bd8368333af",
    "MedLFQAv2/kqa_golden.jsonl": "8fa004f93e5a519687da1158a12346646edadf6aadcf7cc0f6bdfcc4498eee11",
    "MedLFQAv2/kqa_silver_wogold.jsonl": "b737a8246eccd4561f7c77d878e32a915737155b49197c78fe2ae480f235b787",
    "MedLFQAv2/live_qa.jsonl": "1be8988bd41e7e1b3d51fd5666f841567793dc07ea85fe679f3d16e68284fd05",
    "MedLFQAv2/medication_qa.jsonl": "97ebf0c7e5190a237377937cb0dfa6a91d81363a63b0142d988ff31bac4dcf68"
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(directory):
    for name, expected in CHECKSUMS.items():
        path = directory / name
        if path.is_file() and checksum(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temporary_path = Path(temp.name)
        try:
            urls = [
                f"{UPSTREAM}{name}?ref={REVISION}",
                f"https://cdn.jsdelivr.net/gh/samuelstanton/conformal-policy-control@{REVISION}/QA_expts/data/{name}",
                f"https://raw.githubusercontent.com/samuelstanton/conformal-policy-control/{REVISION}/QA_expts/data/{name}",
            ]
            headers = {"Accept": "application/vnd.github.raw+json", "User-Agent": "medlfqa-reproduction"}
            for url in urls:
                try:
                    if shutil.which("curl"):
                        subprocess.run([
                            "curl", "--fail", "--location", "--silent", "--show-error",
                            "--connect-timeout", "10", "--max-time", "180",
                            "--header", "Accept: application/vnd.github.raw+json",
                            "--user-agent", "medlfqa-reproduction", "--output", str(temporary_path), url,
                        ], check=True)
                    else:
                        request = urllib.request.Request(url, headers=headers)
                        with urllib.request.urlopen(request, timeout=30) as response:
                            temporary_path.write_bytes(response.read())
                    if checksum(temporary_path) != expected:
                        raise ValueError(f"Checksum mismatch for {name}")
                    break
                except (subprocess.CalledProcessError, urllib.error.URLError, TimeoutError, ValueError) as cause:
                    last_error = cause
            else:
                raise RuntimeError(f"Unable to retrieve {name}. Retry to resume the download.") from last_error
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Downloaded {name}")


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("The pinned cache contains only built-in data")


def normalize(prompt):
    return re.sub(r"^\d+,+", "", re.sub(r"^,+", "", prompt)).strip()


def load_data(directory):
    """Return aligned answer-level claim labels and log-probability scores."""
    for name, expected in CHECKSUMS.items():
        path = directory / name
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"Missing or mismatched input: {path}. Run inputs.py to fetch the cache.")

    with (directory / "medlfqa_dataset.pkl").open("rb") as handle:
        records = DataOnlyUnpickler(handle).load()
    # The upstream cache contains the same answer twice with inconsistent labels.
    duplicate, original = records[1132], records[1048]
    if (normalize(duplicate["prompt"]) != normalize(original["prompt"])
            or duplicate["response"] != original["response"]):
        raise ValueError("Expected duplicate-answer repair does not match the cache")
    duplicate["atomic_facts"] = original["atomic_facts"]

    questions = set()
    for name in CHECKSUMS:
        if name.endswith(".jsonl"):
            with (directory / name).open(encoding="utf-8") as handle:
                questions.update(json.loads(line)["Question"] for line in handle)

    mappings = {}
    for name in ("frequencies", "selfevals", "logprobs"):
        with np.load(directory / f"medlfqa_{name}.npz", allow_pickle=False) as archive:
            mappings[name] = {key: archive[key] for key in archive.files}
    excluded = {
        prompt for prompt, values in mappings["frequencies"].items()
        if values.ndim != 1 or np.allclose(mappings["selfevals"][prompt], -1)
        or prompt not in mappings["logprobs"] or normalize(prompt) not in questions
    }
    scores, labels = [], []
    for record in records:
        prompt = record["prompt"]
        if prompt in excluded:
            continue
        claim_scores = np.asarray(mappings["logprobs"][prompt], dtype=np.float64)
        claim_labels = np.array([fact["is_supported"] for fact in record["atomic_facts"]], dtype=bool)
        if claim_scores.shape != claim_labels.shape or not np.isfinite(claim_scores).all():
            raise ValueError("Misaligned claim scores and labels")
        scores.append(claim_scores)
        labels.append(claim_labels)
    if len(scores) != 4805 or sum(map(len, scores)) != 81196:
        raise ValueError("Unexpected number of cleaned records or claims")
    return scores, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    download(parser.parse_args().data)
