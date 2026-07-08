"""
Taxonomy-driven parallel corpus generator (Gemini 2.5 Flash via Vertex AI).

For each LEAF domain in a DDC class file (class_0.json), this:
  1. asks Gemini to write N conversational English sentences about that domain
     (seeded by the node's keywords), then
  2. translates each sentence into the 22 scheduled Indic languages
     (native script + natural code-switching).

Reuses the Vertex/Gemini plumbing from generate_corpus.py (make_client, extract_json,
LANGUAGES) and the leaf walker from extract_taxonomy.py.

Outputs (in ./out):
  - class_0_corpus.jsonl   one JSON record per sentence (the resume/checkpoint source)
  - class_0_corpus.csv     same records, long format, UTF-8 BOM for Excel

The run is RESUMABLE: completed domains are recorded in the JSONL and skipped on restart.

Setup is identical to generate_corpus.py (service_account.json + keys.json with
GOOGLE_SERVICE_ACCOUNT_FILE / VERTEX_LOCATION). Then:

    python extract_taxonomy.py class_0.json          # dry count first (no API)
    python generate_taxonomy_corpus.py --limit 3     # smoke run: first 3 domains
    python generate_taxonomy_corpus.py               # full class_0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Reuse the validated Vertex/Gemini plumbing and the leaf walker.
from generate_corpus import LANGUAGES, extract_json, make_client
from extract_taxonomy import division_code, domain_path_str, leaves_from_file

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

OUT_DIR = Path(__file__).parent / "out"
DEFAULT_CLASS_FILE = "class_0.json"
SENTENCES_PER_DOMAIN = 5
ERROR_MARKER = "ERROR"

# Gemini on Vertex (OpenAI-compatible). make_client mints a token from service_account.json.
GEMINI_PROVIDER = {
    "name": "gemini",
    "auth": "vertex",
    "model": "google/gemini-2.5-flash",
    "supports_json_mode": False,      # Vertex OpenAI-compat: rely on prompt + extract_json
    "supports_system_prompt": True,
}

MAX_RETRIES = 5  # per Gemini call, with exponential backoff


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

GENERATION_SYSTEM = (
    "You generate short, natural, CONVERSATIONAL English sentences about a given technical "
    "topic — the kind of thing a real person in India (a student, working professional, or "
    "curious learner) might actually say, ask, text, or post online.\n"
    "Make them realistic and varied: mix a question, an opinion, a request for help, a mild "
    "frustration, and a casual explanation. One sentence each, not too long, and NOT textbook "
    "definitions. Ground them in the topic and the keyword seeds.\n"
    "Return ONLY a JSON object of the form {{\"sentences\": [\"...\", ...]}} with exactly {n} "
    "sentences — no markdown, no commentary.\n"
    "The JSON MUST be strictly valid: use straight double quotes, escape any double quote that "
    "appears inside a sentence as \\\", no trailing commas, and keep each sentence on one line."
)


def translation_system() -> str:
    lang_lines = "\n".join(f'  - "{key}": {label}' for key, label in LANGUAGES.items())
    return (
        "You translate ONE English sentence into 22 Indic languages.\n\n"
        "STYLE — the most important requirement:\n"
        "  * Casual, spoken, conversational register — exactly how a bilingual native speaker "
        "would say it to a friend, NOT a formal or textbook translation.\n"
        "  * Keep natural CODE-SWITCHING: technical terms, tool/product names, acronyms, and "
        "common English words that Indian speakers normally keep in English should stay in "
        "Latin script inside the sentence.\n"
        "  * Write everything else in that language's NATIVE script (Devanagari, Tamil, "
        "Bengali, Perso-Arabic for Urdu/Sindhi/Kashmiri, Ol Chiki or Bengali for Santali, "
        "etc.). Do NOT romanize the whole sentence.\n\n"
        "OUTPUT — return ONLY a single JSON object, no markdown, no commentary. Use exactly "
        "these keys, each mapping to the translated string:\n"
        f"{lang_lines}\n\n"
        "The JSON MUST be strictly valid: straight double quotes, escape any double quote inside "
        "a value as \\\", no trailing commas, no line breaks inside a value."
    )


# --------------------------------------------------------------------------- #
# Gemini calls (with retry/backoff)
# --------------------------------------------------------------------------- #

def _call(client, system: str, user: str, *, temperature: float) -> str:
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=GEMINI_PROVIDER["model"],
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                timeout=120,
            )
            return resp.choices[0].message.content or ""
        except Exception as err:  # noqa: BLE001 - retry transient errors (429/5xx/timeouts)
            last_err = err
            if attempt == MAX_RETRIES - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"Gemini call failed after {MAX_RETRIES} attempts: {last_err}")


def _call_json(client, system: str, user: str, *, temperature: float, parse_retries: int = 2) -> dict:
    """Call Gemini and parse JSON; re-call the model if the JSON is malformed.

    Models occasionally emit invalid JSON (e.g. an unescaped quote inside a value). A fresh
    generation almost always fixes it, so we re-prompt a couple of times before giving up.
    """
    last_err: Exception | None = None
    for _ in range(parse_retries + 1):
        content = _call(client, system, user, temperature=temperature)
        try:
            return extract_json(content)
        except json.JSONDecodeError as err:
            last_err = err
            time.sleep(1)
    raise RuntimeError(f"Could not parse JSON after {parse_retries + 1} attempts: {last_err}")


def generate_sentences(client, leaf: dict, n: int) -> list[str]:
    """N conversational English sentences for one leaf domain."""
    keywords = ", ".join(leaf.get("keywords", []))
    system = GENERATION_SYSTEM.format(n=n)
    user = f'Topic: "{leaf["name"]}"\nKeyword seeds: {keywords}\nWrite {n} sentences.'
    data = _call_json(client, system, user, temperature=0.8)
    sentences = [str(s).strip() for s in (data.get("sentences") or []) if str(s).strip()]
    return sentences[:n]


def translate_sentence(client, sentence: str) -> dict[str, str]:
    """Translate one English sentence into the 22 languages."""
    data = _call_json(client, translation_system(), f'Translate: "{sentence}"', temperature=0.3)
    return {key: str(data.get(key, "")).strip() for key in LANGUAGES}


# --------------------------------------------------------------------------- #
# Output / checkpoint
# --------------------------------------------------------------------------- #

CSV_FIELDS = ["ddc_code", "domain_path", "domain_name", "keywords", "sentence_id", "english", *LANGUAGES.keys()]


def out_paths(class_file: str) -> tuple[Path, Path]:
    stem = Path(class_file).stem  # e.g. "class_0"
    return OUT_DIR / f"{stem}_corpus.jsonl", OUT_DIR / f"{stem}_corpus.csv"


def completed_domains(jsonl_path: Path) -> set[str]:
    """domain_key values already present in the JSONL (so we can skip them on resume)."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["domain_key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def rebuild_csv(jsonl_path: Path, csv_path: Path) -> int:
    """Rebuild the CSV from the JSONL (source of truth). Returns row count."""
    rows = 0
    with csv_path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        if jsonl_path.exists():
            with jsonl_path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    writer.writerow(json.loads(line))
                    rows += 1
    return rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Taxonomy-driven parallel corpus generator.")
    parser.add_argument("--class-file", default=DEFAULT_CLASS_FILE, help="DDC class JSON (default class_0.json)")
    parser.add_argument("--sentences", type=int, default=SENTENCES_PER_DOMAIN, help="English sentences per domain")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N leaf domains (0 = all)")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    jsonl_path, csv_path = out_paths(args.class_file)

    leaves = leaves_from_file(args.class_file)
    if args.limit:
        leaves = leaves[: args.limit]

    client = make_client(GEMINI_PROVIDER)
    if client is None:
        print("Could not build the Gemini/Vertex client. Check service_account.json / keys.json.", file=sys.stderr)
        sys.exit(1)

    done = completed_domains(jsonl_path)
    total = len(leaves)
    print(f"{args.class_file}: {total} leaf domains  ({len(done)} already done, will be skipped)")

    with jsonl_path.open("a", encoding="utf-8") as jsonl:
        for i, leaf in enumerate(leaves, start=1):
            ddc = division_code(leaf["path"])
            dpath = domain_path_str(leaf["path"], leaf["name"])
            domain_key = dpath  # full path uniquely identifies the leaf
            if domain_key in done:
                continue
            print(f"[{i}/{total}] {dpath}")

            try:
                sentences = generate_sentences(client, leaf, args.sentences)
            except Exception as err:  # noqa: BLE001 - never let one domain abort the run
                print(f"    ! generation failed: {err}", file=sys.stderr)
                sentences = []

            records = []
            for sid, sentence in enumerate(sentences, start=1):
                try:
                    translations = translate_sentence(client, sentence)
                except Exception as err:  # noqa: BLE001
                    print(f"    ! translation failed (sentence {sid}): {err}", file=sys.stderr)
                    translations = {key: ERROR_MARKER for key in LANGUAGES}
                records.append({
                    "ddc_code": ddc,
                    "domain_path": dpath,
                    "domain_name": leaf["name"],
                    "keywords": "; ".join(leaf.get("keywords", [])),
                    "sentence_id": sid,
                    "english": sentence,
                    "domain_key": domain_key,
                    **translations,
                })

            # Atomically append the whole domain (so resume sees it as fully done).
            for rec in records:
                jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jsonl.flush()
            done.add(domain_key)

    n_rows = rebuild_csv(jsonl_path, csv_path)
    print(f"\nDone. {n_rows} sentence rows -> {csv_path}")
    print(f"Checkpoint/source of truth: {jsonl_path}")
    print(
        "Flag low-resource languages for native-speaker review: "
        "bodo, dogri, kashmiri, konkani, maithili, manipuri, santali, sindhi"
    )


if __name__ == "__main__":
    main()
