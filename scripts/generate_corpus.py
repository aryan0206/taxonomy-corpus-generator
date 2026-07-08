"""
Parallel corpus generator: English -> 22 scheduled Indic languages, across 4 models.

Generates a conversational, code-switching parallel corpus from 10 English seed
sentences using four models side by side (Sarvam, Gemini, Gemma, Qwen). All four
endpoints are OpenAI-compatible, so a single `openai` client drives every model;
only base_url / api_key / model differ.

Outputs (in ./out):
  - sarvam.csv, gemini.csv, gemma.csv, qwen.csv  (per-model: id, english, <22 langs>)
  - combined_comparison.csv                       (long: id, english, language, <4 models>)

Setup:
  pip install -r requirements.txt
  set SARVAM_API_KEY, GOOGLE_API_KEY, OPENROUTER_API_KEY   (see README.md / .env.example)
  python generate_corpus.py
"""

from __future__ import annotations

import csv
import functools
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

# Optional: load a local .env if python-dotenv is installed (purely a convenience).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _load_keys_json() -> None:
    """Load API keys from a local keys.json next to this script, if present.

    Format (any subset of keys is fine — leave out the ones you don't have):
        {
          "GOOGLE_API_KEY":     "...",   # covers BOTH Gemini and Gemma
          "SARVAM_API_KEY":     "...",
          "OPENROUTER_API_KEY": "..."
        }
    Existing environment variables take precedence over the file.
    """
    keys_file = Path(__file__).parent / "keys.json"
    if not keys_file.exists():
        return
    try:
        data = json.loads(keys_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as err:
        print(f"Warning: could not read keys.json: {err}", file=sys.stderr)
        return
    for name, value in data.items():
        if value and not os.environ.get(name):
            os.environ[name] = str(value)


_load_keys_json()


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

OUT_DIR = Path(__file__).parent / "out"

# Vertex AI region for Gemini/Gemma (override via VERTEX_LOCATION env / keys.json).
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "asia-south1")

# The 22 scheduled languages (8th Schedule of the Indian Constitution).
# Key = JSON-safe identifier used in the model's JSON response and as the CSV column;
# value = human label shown to the model in the prompt.
LANGUAGES: dict[str, str] = {
    "assamese": "Assamese",
    "bengali": "Bengali",
    "bodo": "Bodo",
    "dogri": "Dogri",
    "gujarati": "Gujarati",
    "hindi": "Hindi",
    "kannada": "Kannada",
    "kashmiri": "Kashmiri",
    "konkani": "Konkani",
    "maithili": "Maithili",
    "malayalam": "Malayalam",
    "manipuri": "Manipuri (Meitei)",
    "marathi": "Marathi",
    "nepali": "Nepali",
    "odia": "Odia",
    "punjabi": "Punjabi",
    "sanskrit": "Sanskrit",
    "santali": "Santali",
    "sindhi": "Sindhi",
    "tamil": "Tamil",
    "telugu": "Telugu",
    "urdu": "Urdu",
}

# Low-resource languages where model quality is least certain -> flag for human review.
LOW_RESOURCE = {
    "bodo", "dogri", "santali", "manipuri",
    "sindhi", "konkani", "maithili", "kashmiri",
}

# Four models, all reached through the OpenAI-compatible chat-completions interface.
#   auth = "api_key"  -> reads api_key_env, uses base_url directly
#   auth = "vertex"   -> mints an access token from the service-account file and
#                        computes the Vertex AI OpenAI-compatible base_url
# `supports_json_mode`: whether to send response_format={"type": "json_object"}.
# Vertex's OpenAI-compat layer is conservative about response_format, so we omit it
# for the vertex providers and rely on the strong JSON-only prompt + robust parsing.
PROVIDERS: list[dict] = [
    {
        "name": "sarvam",
        "auth": "api_key",
        "base_url": "https://api.sarvam.ai/v1",
        "api_key_env": "SARVAM_API_KEY",
        "model": "sarvam-m",
        "supports_json_mode": True,
        "supports_system_prompt": True,
    },
    {
        "name": "gemini",
        "auth": "vertex",
        "model": "google/gemini-2.5-flash",
        "supports_json_mode": False,
        "supports_system_prompt": True,
    },
    {
        # Gemma running LOCALLY via Ollama (free, no API key, no network).
        # Setup: `ollama serve` (background) + `ollama pull gemma3:4b`.
        "name": "gemma",
        "auth": "local",
        "base_url": "http://localhost:11434/v1",
        "model": "gemma3:4b",
        "supports_json_mode": False,
        "supports_system_prompt": False,  # Gemma rejects a system role
    },
    {
        # Qwen running LOCALLY via Ollama (free, no API key, no network).
        # Setup: `ollama pull qwen3:8b`.
        "name": "qwen",
        "auth": "local",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "supports_json_mode": False,
        "supports_system_prompt": True,
        "no_think": True,  # skip Qwen3's slow reasoning trace (speeds it up a lot)
    },
]

# 10 realistic, conversational English seed sentences — Jio customer support
# (spoken register, the way a support agent actually talks to a customer).
SENTENCES: list[str] = [
    "Your recharge was successful and the plan is now active.",
    "Can you please tell me your Jio number?",
    "Your data is over, so you'll need to do a recharge.",
    "There's a network issue in your area, our team is working on it.",
    "I've registered your complaint, you'll get an update within 24 hours.",
    "Your new SIM will get activated within 30 minutes.",
    "Please restart your phone once and check if the network is back.",
    "Your bill is due tomorrow, please pay to avoid disconnection.",
    "You can recharge easily through the MyJio app.",
    "Is there anything else I can help you with?",
]

ERROR_MARKER = "ERROR"


# --------------------------------------------------------------------------- #
# Prompting
# --------------------------------------------------------------------------- #

def build_instructions() -> str:
    """Shared instruction text describing the translation task and output format."""
    lang_lines = "\n".join(
        f'  - "{key}": {label}' for key, label in LANGUAGES.items()
    )
    return (
        "You translate a short English sentence into 22 Indic languages.\n\n"
        "STYLE — this is the most important requirement:\n"
        "  * Casual, spoken, conversational register — exactly how a native speaker "
        "would say it to a friend, NOT a formal or textbook translation.\n"
        "  * This is a telecom (Jio) customer-support context. Keep natural "
        "code-switching: leave common English/telecom words that real speakers use "
        "(recharge, plan, data, balance, network, SIM, complaint, bill, payment, app, "
        "update, activate, etc.) in Latin script inside the sentence.\n"
        "  * Write the rest in that language's NATIVE script (Devanagari, Tamil, "
        "Bengali, Perso-Arabic for Urdu/Sindhi/Kashmiri, Ol Chiki/Bengali for Santali, "
        "etc.). Do NOT romanize the whole sentence.\n\n"
        "OUTPUT — return ONLY a single JSON object, no markdown, no commentary. "
        "Use exactly these keys, each mapping to the translated string:\n"
        f"{lang_lines}\n"
    )


def build_user_message(provider: dict, sentence: str) -> str:
    """User message; for models without a system role, instructions are prepended here."""
    task = f'Translate this English sentence:\n\n"{sentence}"'
    msg = task if provider["supports_system_prompt"] else f"{build_instructions()}\n\n{task}"
    # Qwen3 etc. are "thinking" models — append /no_think to skip the slow reasoning
    # trace that otherwise times out on CPU and can garble the JSON output.
    if provider.get("no_think"):
        msg += "\n\n/no_think"
    return msg


def build_messages(provider: dict, sentence: str) -> list[dict]:
    messages: list[dict] = []
    if provider["supports_system_prompt"]:
        messages.append({"role": "system", "content": build_instructions()})
    messages.append({"role": "user", "content": build_user_message(provider, sentence)})
    return messages


# --------------------------------------------------------------------------- #
# Translation
# --------------------------------------------------------------------------- #

def extract_json(text: str) -> dict:
    """Parse a JSON object from a model response, tolerating ```json fences / stray text."""
    text = text.strip()
    if text.startswith("```"):
        # Strip a leading ```json (or ```) fence and the trailing ```.
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text[: -3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: grab the outermost {...} span and try again.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def translate(client: OpenAI, provider: dict, sentence: str) -> dict[str, str]:
    """Return {lang_key: translation} for one sentence; raises on unrecoverable failure."""
    kwargs: dict = {
        "model": provider["model"],
        "messages": build_messages(provider, sentence),
        "temperature": 0.4,
        "timeout": 900,  # generous — local CPU models (Gemma/Qwen via Ollama) can be slow
    }
    if provider["supports_json_mode"]:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Exception | None = None
    for attempt in range(2):  # one retry on parse failure
        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        try:
            data = extract_json(content)
        except json.JSONDecodeError as err:
            last_err = err
            time.sleep(1)
            continue
        # Normalize: ensure every language key is present.
        return {key: str(data.get(key, "")).strip() for key in LANGUAGES}

    raise ValueError(f"Could not parse JSON after retries: {last_err}")


def _service_account_file() -> Path | None:
    """Locate the Vertex service-account JSON (GOOGLE_SERVICE_ACCOUNT_FILE or default)."""
    base = Path(__file__).parent
    configured = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE")
    if configured:
        p = Path(configured)
        return p if p.is_absolute() else base / p
    default = base / "service_account.json"
    return default if default.exists() else None


@functools.lru_cache(maxsize=1)
def _vertex_auth() -> tuple[str, str]:
    """Mint an access token from the service account; return (token, project_id).

    Cached so Gemini and Gemma reuse one token (valid ~1h — fine for this short run).
    """
    sa_path = _service_account_file()
    if sa_path is None or not sa_path.exists():
        raise FileNotFoundError(
            "Vertex service-account file not found. Save your service account JSON next to "
            "this script as 'service_account.json', or set GOOGLE_SERVICE_ACCOUNT_FILE."
        )
    try:
        from google.auth.transport.requests import Request as GoogleAuthRequest
        from google.oauth2 import service_account
    except ImportError as err:
        raise ImportError(
            "Vertex auth needs google-auth. Run: pip install -r requirements.txt"
        ) from err
    creds = service_account.Credentials.from_service_account_file(
        str(sa_path), scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    creds.refresh(GoogleAuthRequest())
    project_id = creds.project_id or json.loads(sa_path.read_text())["project_id"]
    return creds.token, project_id


def make_client(provider: dict) -> OpenAI | None:
    auth = provider.get("auth", "api_key")

    if auth == "api_key":
        api_key = os.environ.get(provider["api_key_env"])
        if not api_key:
            print(
                f"  [skip] {provider['name']}: {provider['api_key_env']} not set",
                file=sys.stderr,
            )
            return None
        return OpenAI(base_url=provider["base_url"], api_key=api_key)

    if auth == "vertex":
        try:
            token, project_id = _vertex_auth()
        except (FileNotFoundError, ImportError) as err:
            print(f"  [skip] {provider['name']}: {err}", file=sys.stderr)
            return None
        base_url = (
            f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1beta1/"
            f"projects/{project_id}/locations/{VERTEX_LOCATION}/endpoints/openapi"
        )
        return OpenAI(base_url=base_url, api_key=token)

    if auth == "local":
        # Local Ollama (OpenAI-compatible). No real key needed; any non-empty string works.
        return OpenAI(base_url=provider["base_url"], api_key="ollama")

    raise ValueError(f"Unknown auth type for provider {provider['name']!r}: {auth}")


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_per_model_csv(name: str, rows: list[dict[str, str]]) -> None:
    """rows: list of {id, english, <lang keys>}."""
    path = OUT_DIR / f"{name}.csv"
    fieldnames = ["id", "english", *LANGUAGES.keys()]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")


def write_combined_csv(results: dict[str, list[dict[str, str]]]) -> None:
    """Long format: id, english, language, <one column per model>."""
    path = OUT_DIR / "combined_comparison.csv"
    model_names = [p["name"] for p in PROVIDERS]
    fieldnames = ["id", "english", "language", *model_names]

    # Index each model's rows by sentence id for quick lookup.
    by_model_id: dict[str, dict[int, dict[str, str]]] = {
        name: {row["id"]: row for row in rows} for name, rows in results.items()
    }

    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for sid, sentence in enumerate(SENTENCES, start=1):
            for lang_key, lang_label in LANGUAGES.items():
                row = {"id": sid, "english": sentence, "language": lang_label}
                for name in model_names:
                    model_row = by_model_id.get(name, {}).get(sid)
                    row[name] = model_row.get(lang_key, "") if model_row else ""
                writer.writerow(row)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    results: dict[str, list[dict[str, str]]] = {}

    for provider in PROVIDERS:
        name = provider["name"]
        print(f"\n=== {name} ({provider['model']}) ===")
        client = make_client(provider)
        if client is None:
            continue

        rows: list[dict[str, str]] = []
        for sid, sentence in enumerate(SENTENCES, start=1):
            print(f"  [{sid}/{len(SENTENCES)}] {sentence!r}")
            try:
                translations = translate(client, provider, sentence)
            except Exception as err:  # noqa: BLE001 - one bad cell shouldn't abort the run
                print(f"    ! failed: {err}", file=sys.stderr)
                translations = {key: ERROR_MARKER for key in LANGUAGES}
            rows.append({"id": sid, "english": sentence, **translations})

        results[name] = rows
        write_per_model_csv(name, rows)

    if results:
        print("\n=== combined ===")
        write_combined_csv(results)
        flagged = ", ".join(sorted(LOW_RESOURCE))
        print(
            f"\nDone. Flag these low-resource languages for native-speaker review: {flagged}"
        )
    else:
        print("\nNo providers ran — set at least one API key. See README.md.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
