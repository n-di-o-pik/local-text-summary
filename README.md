# Local Text Summary

A small, offline NLP project that extracts representative sentences from text.
Written in Python using only the standard library. No API key, account, model
download, telemetry, or network connection is needed.

## Quick start

Requires Python 3.10 or newer. Run from the repository directory:

```bash
python3 local_summary.py examples/article.txt --sentences 2
```

Expected output:

```text
Garden volunteers share tools and learn how to care for plants. Regular garden meetings help volunteers plan planting and watering.
```

Read standard input or get JSON with source indices and relevance scores:

```bash
printf 'Local tools protect privacy. Local tools work offline. Cats sleep.' | python3 local_summary.py - -n 2 --json
```

Use it from Python:

```python
from local_summary import summarize

for sentence in summarize("Plants need water. Plants need sunlight. Trains run on rails.", count=2):
    print(sentence.index, sentence.text)
```

## How it works

1. Split plain text into sentences and remove duplicate sentences.
2. Tokenize Unicode words and filter a small English/French stop-word list.
3. Build normalized TF-IDF vectors and their document centroid.
4. Rank sentences by cosine similarity to the centroid, select the requested
   number, and return them in their original order.

This is statistical, extractive NLP: it selects source text rather than generating
new text. Scores measure similarity within one document; they are not confidence
or factual accuracy estimates. Empty input returns an empty summary. Ties keep
source order. JSON indices are zero-based before deduplication.

## Limits and privacy

The sentence splitter is deliberately simple. Abbreviations, lists, code, and
unusual punctuation can produce imperfect boundaries. English and French are
the initial focus; there is no language detection or quality benchmark yet.
Short texts may not become much shorter, and relevant minority topics may be
omitted. Selected sentences can retain mistakes or sensitive information from
the input. Check a summary before sharing it.

The CLI reads only the named file or standard input and writes only to standard
output. It does not crawl directories or save input. Input must be UTF-8 and is
limited to 1 MiB. The Python function processes the string supplied by its caller;
the CLI size limit does not apply to that function.

## Tests and contributions

```bash
python3 -m unittest discover -s tests -v
```

Contributions are welcome: better sentence segmentation, additional language
tests, and evaluation on openly licensed datasets. Start with a small issue or
pull request and include a reproducible example using synthetic or public text.
See [CONTRIBUTING.md](CONTRIBUTING.md).

MIT licensed. This is an early project; no adoption or performance claims are made.

## En français

Un petit projet de traitement du langage qui résume un texte en sélectionnant
ses phrases les plus représentatives. Tout fonctionne localement, sans clé API
ni dépendance externe. Les textes français et leurs accents sont acceptés.

```bash
printf 'Les jardins réunissent les voisins. Les voisins partagent leurs outils. Le train arrive à midi.' | python3 local_summary.py - -n 2
```

Le résumé reprend les phrases du texte : vérifiez son contenu avant de le partager.
