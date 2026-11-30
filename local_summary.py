"""Offline extractive text summarization using TF-IDF centroid similarity.

Python 3.10+, standard library only. No network access or model downloads.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys


STOP_WORDS = frozenset("""
a an and are as at be been but by for from has have he her his i in is it its
of on or our she that the their them they this to was we were will with you your
au aux avec ce ces cette dans de des du elle en est et eux il ils je la le les
leur lui ma mais me mes moi mon ne nos notre nous on ou par pas pour que qui sa
se ses son sur ta te tes toi ton tu un une vos votre vous à ça été être
""".split())
MAX_INPUT_BYTES = 1_048_576


@dataclass(frozen=True)
class Sentence:
    """A verbatim source sentence; index is zero-based in the split input."""

    index: int
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"[^\W\d_]+", text.casefold())
            if word not in STOP_WORDS]


def summarize(text: str, count: int = 3) -> list[Sentence]:
    """Rank unique sentences by cosine similarity to a TF-IDF centroid.

    Return selected sentences in source order. Empty input returns an empty list.
    If every sentence contains only stop words, source order breaks the tie.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text)
             if part.strip()]
    unique = []
    seen = set()
    for index, part in enumerate(parts):
        key = " ".join(part.casefold().split())
        if key not in seen:
            seen.add(key)
            unique.append((index, part, Counter(tokenize(part))))
    if not unique:
        return []
    frequency = Counter(word for _, _, terms in unique for word in terms)
    vectors = []
    centroid: Counter[str] = Counter()
    for _, _, terms in unique:
        vector = {word: amount * (1 + math.log((1 + len(unique)) /
                                              (1 + frequency[word])))
                  for word, amount in terms.items()}
        norm = math.sqrt(sum(value * value for value in vector.values()))
        normalized = {word: value / norm for word, value in vector.items()} if norm else {}
        vectors.append(normalized)
        centroid.update(normalized)
    centroid_norm = math.sqrt(sum(value * value for value in centroid.values()))
    ranked = []
    for (index, part, _), vector in zip(unique, vectors):
        score = (sum(value * centroid[word] for word, value in vector.items()) /
                 centroid_norm) if centroid_norm else 0.0
        ranked.append(Sentence(index, part, score))
    chosen = sorted(ranked, key=lambda sentence: (-sentence.score, sentence.index))[:count]
    return sorted(chosen, key=lambda sentence: sentence.index)


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="UTF-8 text file; omit or use - for stdin")
    parser.add_argument("-n", "--sentences", type=positive_int, default=3)
    parser.add_argument("--json", action="store_true", help="include source indices and scores")
    args = parser.parse_args(argv)
    try:
        if args.file and args.file != "-":
            with Path(args.file).open("rb") as stream:
                raw = stream.read(MAX_INPUT_BYTES + 1)
        else:
            raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            parser.error("input exceeds the 1 MiB limit")
        text = raw.decode("utf-8")
    except (OSError, UnicodeError):
        parser.error("cannot read input; provide a readable UTF-8 text file")
    selected = summarize(text, args.sentences)
    if args.json:
        print(json.dumps({"sentences": [asdict(sentence) for sentence in selected]},
                         ensure_ascii=False, indent=2))
    else:
        print(" ".join(sentence.text for sentence in selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
