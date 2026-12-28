# vault-lite

`vault-lite` is a lightweight local CLI for searching local Markdown and Obsidian vaults.

It uses manual indexing, SQLite FTS5, and sqlite-vec where available. Embeddings can come from OpenAI or the offline Ruri CPU worker. Neither mode requires a background server.

## OpenAI installation

Build the release binary:

```bash
cargo build --release
```

Install it on your local PATH with a symlink:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/target/release/vault-lite" ~/.local/bin/vault-lite
```

Create the local config:

```bash
mkdir -p ~/.config/vault-lite
cp config.example.toml ~/.config/vault-lite/config.toml
```

Keep secrets out of `config.toml`. Prefer `VAULT_LITE_OPENAI_API_KEY`, then `OPENAI_API_KEY`, and finally fall back to `~/.config/vault-lite/openai_api_key`.

```bash
mkdir -p ~/.config/vault-lite
printf '%s' 'sk-...' > ~/.config/vault-lite/openai_api_key
chmod 600 ~/.config/vault-lite/openai_api_key
```

## Commands

```bash
vault-lite index
vault-lite search "query"
vault-lite search "query" --json --limit 8
vault-lite read "20_Atomic/qmd.md"
vault-lite read "20_Atomic/qmd.md" --lines 20:80
vault-lite status
vault-lite rebuild
```

## Local Ruri for WSL

Use a separate private directory for each release, including a fresh database.
The local profile is `embedding_base_url = "local://ruri"` with
`embedding_model = "cl-nagoya/ruri-v3-130m"`. Keep the original vault and
ignore settings. Do not reuse another model's DB. An optional
`keyword_only_path_sha256` array accepts lowercase SHA-256 digests of UTF-8
vault-relative paths with forward slashes. Held paths stay searchable through
keywords and their text never goes to the embedding worker.

1. Get the [Ruri v3 130M files](https://huggingface.co/cl-nagoya/ruri-v3-130m/tree/e3114c6ee10dbab8b4b235fbc6dcf9dd4d5ac1a6) at that revision. The weights must match the digest in `local/export_ruri.py`. Keep models and private data outside Git.
2. From the repository, run the following with `RELEASE` set to a new user-only directory and `SOURCE` set to the downloaded snapshot. Use Python 3.12 and install bubblewrap on the host. The export environment is only needed to convert the model.

```bash
umask 077
uv venv --python /usr/bin/python3 "$RELEASE/export-env"
uv pip install --python "$RELEASE/export-env/bin/python" --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' 'transformers==4.57.6' 'numpy==2.3.5' 'sentencepiece==0.2.1' 'protobuf==6.33.6' 'onnx==1.20.0'
"$RELEASE/export-env/bin/python" local/export_ruri.py "$SOURCE" "$RELEASE/model"
uv venv --python /usr/bin/python3 "$RELEASE/env"
uv pip install --python "$RELEASE/env/bin/python" 'numpy==2.3.5' 'tokenizers==0.22.2' 'onnxruntime==1.23.2'
cargo build --locked --release
install -Dm700 target/release/vault-lite "$RELEASE/bin/vault-lite"
install -Dm700 local/ruri-run "$RELEASE/bin/ruri-run"
install -Dm600 local/ruri.py "$RELEASE/local/ruri.py"
```

3. Prepare `$RELEASE/local.toml` with the two fields above, a distinct absolute `db_path`, the original `vault_path`, exclusions and any holds. Run `"$RELEASE/bin/vault-lite" --config "$RELEASE/local.toml" index --finish-local`. Check status, keyword, embedding, hybrid and read on a known note before switching. Keep the old executable, config and DB for rollback.
4. On normal updates `index` saves text and FTS before inference, drops stale vectors, and leaves slow or unavailable vectors pending. Completed chunks are retained by content hash within each file. The next index retries missing chunks and recomputes edited text. Use `index --finish-local` for a longer manual backfill, which fails if any are still pending. A local rebuild cannot promote an incomplete replacement.
5. `status` separates pending, keyword-only and failed work. Local hybrid warns and returns keyword matches if inference is down. Explicit embedding-only mode reports failure. Local hybrid adds one rank-one vote to the top keyword result that matches all terms, so a strong lexical match can compete with weaker results appearing in both lists. A broken FTS index is an error. The local profile never reads API keys. The worker uses a private pipe, no network, and separate query and document prefixes. Starting a separate CLI command includes model startup time.

## Config

Config lives at:

```text
~/.config/vault-lite/config.toml
```

`--config <PATH>` (global, before or after the subcommand) points the binary at
another config, so one build can serve several corpora. Each config needs its
own `db_path`; `ignore` in a config replaces the defaults entirely (the default
list ignores `plans/**`, so a corpus that wants plans must spell its own list).

```bash
vault-lite --config ~/.config/vault-lite/workspace.toml index
vault-lite --config ~/.config/vault-lite/workspace.toml search "query" --json
```

Persistent DB lives at:

```text
~/.local/share/vault-lite/index.sqlite
```

API key resolution:

```text
1. VAULT_LITE_OPENAI_API_KEY
2. OPENAI_API_KEY
3. ~/.config/vault-lite/openai_api_key
```

Default ignore patterns:

```text
.git/**
.obsidian/**
.trash/**
node_modules/**
plans/**
*.canvas
```

If you define `ignore = [...]` explicitly in `config.toml`, that list replaces the defaults. Keep `plans/**` in the list if you want everyday vault search to stay focused on notes instead of agent plan artifacts.

## Indexing

Indexing is manual:

```bash
vault-lite index
```

`vault-lite search` never reindexes the vault. It only embeds the query, then searches the existing SQLite index. Run `vault-lite index` after changing notes when you want those changes reflected in search results.

Search ranking lightly favors reusable knowledge notes when scores are close: `20_Atomic/` first, then `10_Notes/` and `30_MOC/`. This keeps everyday results focused without hiding other indexed notes.

`vault-lite rebuild` is the full reset path. It first builds and indexes a replacement database at a temporary path. Only after that temporary database has been opened, migrated, and fully indexed successfully does it promote the replacement into place. If a live database already exists, `vault-lite rebuild` moves it aside to a unique backup name such as `index.sqlite.backup-YYYYmmddHHMMSS.ffffff-pid12345` before swapping the rebuilt database into place. If rebuild work fails before promotion, the live database is left untouched.

## Agent Usage

For local Markdown / Obsidian semantic search, prefer:

```bash
vault-lite search "<query>" --json --limit 8
```

Then read relevant files with:

```bash
vault-lite read "<relative/path.md>"
```

