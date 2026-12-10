# Attune pack library

Domain packs add vocabulary and practice sentences for a field of work. The app reads
`index.json` from this folder, checks each pack file against its `sha256`, and installs it.

## Pack format (schema 1)

```json
{
  "schema": 1,
  "id": "my-field",
  "title": "My Field",
  "description": "One line about who this pack is for.",
  "language": "en",
  "terms": ["term one", "term two"],
  "sentences": [
    {
      "id": "my-field-01",
      "text": "A natural sentence a professional would say aloud."
    }
  ],
  "source": "library",
  "author": "your name (optional)"
}
```

Rules, checked by the app:

- `id` matches `^[a-z0-9-]{3,48}$`, and the file is named `<id>.json`.
- `language` is `en`.
- 10 to 100 `terms`; 20 to 60 `sentences`, each 6 to 30 words.
- Every term appears (any letter case) in at least one sentence.
- The file is at most 512 KB.
- When you update a pack, only append new sentences at the end and never reorder or remove
  existing ones. Every fifth sentence (by position) is held out for testing, so changing the
  order moves recorded sentences between the train and test sets.

## Index

`index.json` is `{ "schema": 1, "packs": [{ id, title, description, terms_count, sentences_count, path, sha256 }] }`.
`path` is relative to this folder. `sha256` is the SHA-256 of the exact bytes of the pack file
(these files are stored with LF line endings; see `.gitattributes`).

## Submitting a pack

1. Add `packs/<id>.json` with `"source": "library"`.
2. Add an entry to `index.json`. Compute the hash with `sha256sum packs/<id>.json`
   (or `Get-FileHash -Algorithm SHA256` on Windows).
3. Run `cargo test --lib voice::packs` in `src-tauri` and open a pull request.

Write original sentences. Do not copy text from books, papers or websites.
