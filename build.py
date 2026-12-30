"""Builds the notebooks and the website from models.json. Run: python build.py"""
import html
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
cfg = json.loads((ROOT / "models.json").read_text("utf-8"))
runtime = (ROOT / "src/runtime.py").read_text("utf-8")
chat = (ROOT / "src/chat.html").read_text("utf-8")
any_model = (ROOT / "src/any_model.py").read_text("utf-8")
catalogue = (ROOT / "src/catalogue.js").read_text("utf-8")
site = (ROOT / "src/site.html").read_text("utf-8")


def cell(kind, text, **extra):
    return {"cell_type": kind, "metadata": extra, "source": text.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}


GO = ("Click **Run all** at the top of this page and wait a few minutes. The chat window appears below, on this page.\n\n")


def keep_notes(size):
    return ("Keep this tab open while it downloads.\n\n"
            "**If the chat stops responding or you refresh the page,** click **Run all** again. "
            "While your Colab session is still running, your chat comes back and nothing is downloaded again. "
            "Colab ends a session when it is left idle for a while. Then the chat is gone and the model has to download again.\n\n"
            "**To avoid downloading again in a new session,** tick **KEEP_IN_DRIVE** below before you click Run all. "
            f"It keeps the model in your own Google Drive, using {size} (a free account has 15 GB). "
            "Colab will ask for permission to use your Drive. Tick it each time you open this notebook.")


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
    if m["note"]:
        intro += f"\n\n**Please note:** {m['note']}"
    model = {k: v for k, v in m.items() if k not in ("base", "tested", "params")}  # those are only for the website
    if "template" in m:  # for model files that ship without their own chat template
        model["template"] = (ROOT / "src/templates" / m["template"]).read_text("utf-8")
    return page(m["id"], intro, KEEP + f"MODEL = {model!r}")


def any_notebook():
    intro = ("# Chat with the model you picked\n\n"
             f"1. Paste the setup code from [the website]({cfg['site_url']}) into the **SETUP_CODE** box below.\n"
             "2. Click **Run all** at the top of this page and wait a few minutes. The chat window appears below, on this page.\n\n"
             "The first run downloads the model into this Colab session, not your Google Drive. " + keep_notes("up to 9.5 GB"))
    return page("any-model", intro, "SETUP_CODE = \"\" # @param {type:\"string\"}\n" + KEEP
                + f"SITE = {cfg['site_url']!r}\nPURPOSES = {cfg['purposes']!r}\n\n" + any_model)


def script(value):
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")  # safe inside a <script> tag


def write(path, text):
    path = ROOT / path
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, "utf-8", newline="\n")
    print("wrote", path.relative_to(ROOT))


for m in cfg["models"]:
    write(f"notebooks/{m['id']}.ipynb", json.dumps(notebook(m), indent=1, ensure_ascii=False) + "\n")
write("notebooks/any-model.ipynb", json.dumps(any_notebook(), indent=1, ensure_ascii=False) + "\n")

shown = ("id", "purpose", "name", "summary", "repo", "file", "base", "tested", "size_gb", "params", "license", "note")
data = {"__MODELS__": [{k: m[k] for k in shown} for m in cfg["models"]], "__FAMILIES__": cfg["families"],
        "__ENGINE__": cfg["engine_architectures"],
        "__COLAB__": f"https://colab.research.google.com/github/{cfg['github_repo']}/blob/{cfg['branch']}/notebooks/"}
page_html = site.replace("__SITE__", html.escape(cfg["site_name"])).replace("__REPO__", html.escape(cfg["github_repo"]))
for key, value in data.items():
    page_html = page_html.replace(key, script(value))
write("docs/index.html", page_html.replace("__CATALOGUE__", catalogue))
shutil.copytree(ROOT / "src/fonts", ROOT / "docs/fonts", dirs_exist_ok=True)
