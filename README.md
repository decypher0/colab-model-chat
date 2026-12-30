# Colab Model Chat

A website that lists open AI models by purpose. Each model opens as a notebook in the visitor's own Google Colab, runs on the free GPU, and shows a chat window inside the notebook.

## Try a notebook

1. Go to https://colab.research.google.com, choose File > Upload notebook, and pick a file from `notebooks/`.
2. Click Run all at the top (or Runtime > Run all) and wait a few minutes.
3. Chat in the window that appears under the cell.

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
- `src/runtime.py`: what the notebook runs
- `src/chat.html`: the chat window
- `src/site.html`, `src/fonts/`: the website
- `refresh.mjs`, `catalogue.json`: the daily model list
- `notebooks/` and `docs/`: built files, do not edit by hand
