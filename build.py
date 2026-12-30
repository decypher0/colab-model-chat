"""Builds the notebooks and the website from models.json. Run: python build.py"""
import datetime
import html
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
cfg = json.loads((ROOT / "models.json").read_text("utf-8"))
runtime = (ROOT / "src/runtime.py").read_text("utf-8")
chat = (ROOT / "src/chat.html").read_text("utf-8")
found = json.loads((ROOT / "catalogue.json").read_text("utf-8"))  # made by refresh.mjs
site = (ROOT / "src/site.html").read_text("utf-8")


def cell(kind, text, **extra):
    return {"cell_type": kind, "metadata": extra, "source": text.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}


GO = ("Click **Run all** at the top of this page and wait a few minutes. The chat window appears below, on this page.\n\n"
      "To ask about a file, click **Attach** in the chat. PDF, Word, Excel, CSV, text and code files work, and they stay in your Colab session.\n\n")


def keep_notes(size):
    return ("Keep this tab open while it downloads.\n\n"
            "**If the chat stops responding or you refresh the page,** click **Run all** again. "
            "While your Colab session is still running, your chat comes back and nothing is downloaded again. "
            "Colab ends a session when it is left idle for a while. Then the chat is gone and the model has to download again.\n\n"
            "**To avoid downloading again in a new session,** tick **KEEP_IN_DRIVE** below before you click Run all. "
            f"It keeps the model in your own Google Drive, using {size} (a free account has 15 GB). "
            "Colab will ask for permission to use your Drive. Tick it each time you open this notebook.\n\n"
            "**To work on a whole project,** tick **KEEP_IN_DRIVE** too. The chat then has a **Project** button for a zip or a folder. "
            "The model opens the files each question needs, and you can download the project with its changes.")


def page(name, intro, settings):
    code = ("# @title Start the chat { display-mode: \"form\" }\n" + settings
            + f"\n\nCHAT_HTML = {json.dumps(chat)}\n\n{runtime}")
    return {"nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"name": name + ".ipynb", "provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [cell("markdown", intro), cell("code", code, cellView="form")]}


KEEP = "KEEP_IN_DRIVE = False # @param {type:\"boolean\"}\n"


def notebook(m):
    intro = (f"# {m['purpose']}: {m['name']}\n\n" + GO
             + f"The first run downloads about {m['size_gb']} GB into this Colab session, not your Google Drive. "
             + keep_notes(f"about {m['size_gb']} GB"))
    if "tested" not in m:
        intro += "\n\n**We have not tested this model.** If it does not start, pick another one on [the website](" + cfg["site_url"] + ")."
    if m["note"]:
        intro += f"\n\n**Please note:** {m['note']}"
    model = {k: v for k, v in m.items() if k not in ("base", "tested", "params", "maker", "downloads", "scores")}  # those are only for the website
    if "template" in m:  # for model files that ship without their own chat template
        model["template"] = (ROOT / "src/templates" / m["template"]).read_text("utf-8")
    return page(m["id"], intro, KEEP + f"MODEL = {model!r}")


def fetched(m):
    """Fill in what a model from the daily list needs, the same way as the ones in models.json."""
    return {**m, **cfg["purposes"][m["purpose"]], "context": 16384, "note": "", "save_as": m["repo"].replace("/", "--") + "--" + m["file"]}


def script(value):
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")  # safe inside a <script> tag


def write(path, text):
    path = ROOT / path
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, "utf-8", newline="\n")
    print("wrote", path.relative_to(ROOT))


models = [{**m, **found["own"].get(m["id"], {})} for m in cfg["models"]] + [fetched(m) for m in found["models"]]
for m in models:
    write(f"notebooks/{m['id']}.ipynb", json.dumps(notebook(m), indent=1, ensure_ascii=False) + "\n")
for path in (ROOT / "notebooks").glob("*.ipynb"):
    if path.stem not in {m["id"] for m in models}:
        path.unlink()  # no longer on the website
        print("removed", path.relative_to(ROOT))

shown = ("id", "purpose", "name", "summary", "repo", "base", "tested", "size_gb", "params", "license", "note", "downloads", "scores")
day = datetime.date.fromisoformat(found["updated"])
page_html = site
for key, value in {"SITE": html.escape(cfg["site_name"]), "REPO": html.escape(cfg["github_repo"]), "COUNT": str(len(models)),
                   "UPDATED": f"{day.day} {day:%B %Y}",
                   "COLAB": script(f"https://colab.research.google.com/github/{cfg['github_repo']}/blob/{cfg['branch']}/notebooks/"),
                   "MODELS": script([{k: m[k] for k in shown if k in m} for m in models])}.items():
    page_html = page_html.replace(f"__{key}__", value)
write("docs/index.html", page_html)
shutil.copytree(ROOT / "src/fonts", ROOT / "docs/fonts", dirs_exist_ok=True)
