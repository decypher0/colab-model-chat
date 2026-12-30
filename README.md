# Colab Model Chat

A website that lists open AI models by purpose. Each model opens as a notebook in the visitor's own Google Colab, runs on the free GPU, and shows a chat window inside the notebook.

## Try a notebook

1. Go to https://colab.research.google.com, choose File > Upload notebook, and pick a file from `notebooks/`.
2. Click Run all at the top (or Runtime > Run all) and wait a few minutes.
3. Chat in the window that appears under the cell.

## Change or add a model

Edit `models.json`, then run `python build.py`. It rebuilds every notebook and the website. Models must be a single GGUF file on Hugging Face, ideally under about 9 GB so they fit the free T4 GPU with room for the chat. If a model file has no chat template of its own, add one to `src/templates/` and name it in `template`.

## Publish

1. Put this folder in a public GitHub repository.
2. Set `github_repo` in `models.json` to `your-name/your-repo`, run `python build.py`, and push.
3. In the repository's Settings > Pages, serve the `docs` folder from the `main` branch.

## Files

- `models.json`: the list of models and their settings
- `src/runtime.py`: what the notebook runs
- `src/chat.html`: the chat window
- `src/site.html`: the website template
- `notebooks/` and `docs/`: built files, do not edit by hand
