# Colab Model Chat

A website that lists open AI models by purpose: chat, coding, translation, text to speech, voice cloning, speech to text and image generation. Each model opens as a notebook in the visitor's own Google Colab, runs on the free GPU, and shows its window inside the notebook.

## Try a notebook

1. Go to https://colab.research.google.com, choose File > Upload notebook, and pick a file from `notebooks/`.
2. Click Run all at the top (or Runtime > Run all) and wait a few minutes.
3. Chat in the window that appears under the cell.

## Ask about a file

Click Attach in the chat, or drop a file on it. PDF, Word (.docx), Excel (.xlsx), CSV, text and code files work, up to 5 files of 20 MB each. Pictures and scanned pages are not read.

- Files stay in the visitor's own Colab session. New chat or Remove takes them out of the chat.
- A short file is given to the model in full. A long one is read in parts of about 5,000 tokens: the model makes notes on each part for the question, then answers from the notes. It reads at most 12 parts per question, very roughly 100 pages, and a line under the answer says what was and wasn't read.
- When the model rewrites an attached text or code file, the new version appears under the answer, with its original name, to compare, download or undo. It is saved only if it is complete: shortened or cut-off versions are refused with the reason. Python and JSON files are checked for mistakes, but nothing is ever run.
- For CSV and Excel files, row counts, totals and averages are calculated from every row and given to the model with the text.
- Reading a PDF downloads one pinned library (pypdfium2) into the notebook's own folder. It is never installed, so it can't clash with Colab's packages.

## Work on a project

Tick `KEEP_IN_DRIVE` before clicking Run all, then click Project in the chat and pick a zip or a folder (up to 50 MB and 5,000 files). Ask a question or for a change. The model sees the list of files, chooses the ones that matter, and reads those. A line under the answer names the files it read.

- Changed files can be compared, downloaded or undone, and the whole project can be downloaded as a zip.
- Google Drive keeps each project in `Colab Model Chat/Projects/<name>`: `original.zip` is never changed, `changes.json` holds the changes, and `changed.zip` is the last download. Projects can be opened again in a later session.
- The project is only read as text. Its code is never run, and nothing is unpacked onto the disk.
- Secrets such as `.env` files and keys, folders such as `node_modules` and `.git`, links, and paths that point outside the project are left out of every copy, and the chat lists them. Secrets written inside ordinary code files are not detected.
- These models read about 8,000 tokens of files at a time, so small, specific requests work best.

## Voice and image models

These are chosen by hand in the `studio` list in `models.json`. Each has a `kind`: `speak`, `clone`, `listen` or `draw`.

- Voice models run on [audio.cpp](https://github.com/0xShug0/audio.cpp), image models on [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Both are pinned to one release and checked against a checksum. Nothing is installed into Colab. If the first voice engine can't start, the notebook tries an older release.
- Results stay in the Colab session. Run all brings them back while the session lives, but they are gone when it ends, so download what matters.
- Long text is spoken in parts and joined. Long recordings are cut at quiet moments.
- Voice cloning asks the visitor to confirm that they may use the voice. Colab bans deepfakes.
- Every voice and image model was run on a computer without a GPU. None has been run on a real Colab GPU yet, which is what `"tested": "cpu"` means.

## If the chat stops responding

Click Run all again. While the Colab session is still running, the chat comes back and nothing is downloaded again. Once Colab has ended the session, its disk is gone, so the chat is lost and the model has to download again.

To skip that download in later sessions, tick `KEEP_IN_DRIVE` in the notebook before clicking Run all. It keeps the model in your own Google Drive, in the folder `Colab Model Chat`, using about 5 GB per model.

## How the website gets its models

- The models in `models.json` come first. Each has its own notebook and says how far it was tested.
- The rest come from `refresh.mjs`, which reads Hugging Face's public list with no key and saves its picks in `catalogue.json`. It keeps chat models from a short list of makers that come as one Q4_K_M file, use an engine type this llama.cpp release knows, and should fit a free T4. Models with their safety training removed are left out unless you add them to `models.json` yourself.
- A GitHub Action (`.github/workflows/refresh.yml`) runs this every day, builds a notebook for each model, and publishes the result. To run it now, open the repository's Actions tab, choose Refresh models, then Run workflow.
- If Hugging Face can't be read, the run fails and the website keeps its last list. Models that leave the list lose their notebook.
- Scores come from the evaluation results listed on each model's Hugging Face page, with a link to the source. A model without one says so.
- Purposes for fetched models come from `families` in `models.json`, matched by name and written from the makers' own descriptions.

## Change or add a model

Edit `models.json`, then run `python build.py`. It rebuilds every notebook and the website. Models must be a single GGUF file on Hugging Face, ideally under about 9 GB so they fit the free T4 GPU with room for the chat. If a model file has no chat template of its own, add one to `src/templates/` and name it in `template`. Set `tested` to `colab` or `cpu`.

If you change the llama.cpp release in `src/runtime.py`, update `engine_architectures` in `models.json` from that release's `src/llama-arch.cpp`.

## Publish

1. Put this folder in a public GitHub repository.
2. Set `github_repo` in `models.json` to `your-name/your-repo`, run `python build.py`, and push.
3. In the repository's Settings > Pages, serve the `docs` folder from the `main` branch.

## Files

- `models.json`: the list of models and their settings
- `src/common.py`: downloads, Google Drive and starting an engine, used by every notebook
- `src/runtime.py`, `src/chat.html`: the chat
- `src/studio.py`, `src/studio.html`: the voice and image window
- `src/site.html`, `src/fonts/`: the website
- `refresh.mjs`, `catalogue.json`: the daily model list
- `notebooks/` and `docs/`: built files, do not edit by hand
