# Taxonomy Corpus Generator

### Multilingual Taxonomy-Driven Corpus Generation Framework

A taxonomy-driven multilingual corpus generation framework for building structured conversational datasets using Large Language Models (LLMs).

The framework automatically traverses hierarchical taxonomies, generates realistic conversational English utterances for every leaf domain, and translates them into all **22 Scheduled Indic Languages** while preserving native scripts and natural code-switching.

---

## Features

- Hierarchical taxonomy parsing
- Automatic leaf-node extraction
- AI-generated conversational datasets
- Translation into all 22 Scheduled Indic Languages
- Native script support
- Natural code-switching
- Multiple LLM backends
  - Gemini
  - Gemma
  - Qwen
  - Sarvam
- Resume-safe checkpointing
- JSONL & CSV export
- Modular Python architecture

---

# Pipeline

```text
                  Taxonomy JSON
                       │
                       ▼
        Extract Hierarchical Leaf Nodes
                       │
                       ▼
      Generate Conversational English
             using Large Language Models
                       │
                       ▼
     Translate into 22 Indic Languages
                       │
                       ▼
      Validate & Format Generated Data
                       │
                       ▼
          Export JSONL & CSV Corpus
```

---

## Repository Structure

```text
taxonomy-corpus-generator
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data
│   ├── class_6.json
│   └── jio.json
│
├── scripts
│   ├── analyze_jio.py
│   ├── extract_taxonomy.py
│   ├── generate_corpus.py
│   ├── generate_taxonomy_corpus.py
│   └── jsonl_to_csv.py
│
└── out
    ├── jio_corpus.csv
    ├── jio_corpus.jsonl
    └── jio_corpus_new.csv
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Workflow

### 1. Extract taxonomy

```bash
python scripts/extract_taxonomy.py data/class_6.json
```

### 2. Generate English conversations

```bash
python scripts/generate_taxonomy_corpus.py
```

### 3. Generate multilingual corpus

```bash
python scripts/generate_corpus.py
```

---

## Supported Languages

The framework supports all **22 Scheduled Languages of India**:

| Language | Language |
|----------|----------|
| Assamese | Manipuri (Meitei) |
| Bengali | Marathi |
| Bodo | Nepali |
| Dogri | Odia |
| Gujarati | Punjabi |
| Hindi | Sanskrit |
| Kannada | Santali |
| Kashmiri | Sindhi |
| Konkani | Tamil |
| Maithili | Telugu |
| Malayalam | Urdu |

Each translation preserves:

- Native writing script
- Natural conversational style
- Indian code-switching patterns
- Telecom domain terminology

---

## Output

The generated corpus is exported in:

- JSONL
- CSV

making it suitable for:

- Multilingual NLP
- Machine Translation
- Conversational AI
- Speech Synthesis
- LLM Fine-tuning
- Indic AI Research

---

## Future Work

- Human evaluation metrics
- Automatic quality scoring
- Hugging Face Dataset support
- Additional multilingual benchmarks
- Larger taxonomy support
