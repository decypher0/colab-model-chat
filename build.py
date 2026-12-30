"""Builds the notebooks and the website from models.json. Run: python build.py"""
import html
import json
import pathlib

ROOT = pathlib.Path(__file__).parent
cfg = json.loads((ROOT / "models.json").read_text("utf-8"))
runtime = (ROOT / "src/runtime.py").read_text("utf-8")
chat = (ROOT / "src/chat.html").read_text("utf-8")
site = (ROOT / "src/site.html").read_text("utf-8")


def cell(kind, text, **extra):
    return {"cell_type": kind, "metadata": extra, "source": text.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}


def notebook(m):
    intro = (f"# {m['purpose']}: {m['name']}\n\n"
             "Click **Run all** at the top of this page and wait a few minutes. The chat window appears below, on this page.\n\n"
             f"The first run downloads about {m['size_gb']} GB into this Colab session, not your Google Drive. "
             "Keep this tab open while it downloads.\n\n"
             "**If the chat stops responding or you refresh the page,** click **Run all** again. "
             "While your Colab session is still running, your chat comes back and nothing is downloaded again. "
             "Colab ends a session when it is left idle for a while. Then the chat is gone and the model has to download again.\n\n"
             f"**To avoid downloading again in a new session,** tick **KEEP_IN_DRIVE** below before you click Run all. "
             f"It keeps the model in your own Google Drive, using about {m['size_gb']} GB (a free account has 15 GB). "
             "Colab will ask for permission to use your Drive. Tick it each time you open this notebook.")
    if m["note"]:
        intro += f"\n\n**Please note:** {m['note']}"
    model = dict(m)
    if "template" in m:  # for model files that ship without their own chat template
        model["template"] = (ROOT / "src/templates" / m["template"]).read_text("utf-8")
    code = ("# @title Start the chat { display-mode: \"form\" }\n"
            "KEEP_IN_DRIVE = False # @param {type:\"boolean\"}\n"
            f"MODEL = {model!r}\n\nCHAT_HTML = {json.dumps(chat)}\n\n{runtime}")
    return {"nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"name": m["id"] + ".ipynb", "provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [cell("markdown", intro), cell("code", code, cellView="form")]}


def card(m):
    e = html.escape
    if cfg["github_repo"]:
        link = f"https://colab.research.google.com/github/{cfg['github_repo']}/blob/{cfg['branch']}/notebooks/{m['id']}.ipynb"
        button = f'<a class="btn" href="{e(link)}" target="_blank" rel="noopener">Open in Colab</a>'
    else:
        button = '<span class="btn off">Not published yet</span>'
    note = f'<p class="note">{e(m["note"])}</p>' if m["note"] else ""
    return (f'<article class="model"><div><h3>{e(m["purpose"])}</h3><p>{e(m["summary"])}</p>'
            f'<p class="meta">{e(m["name"])}, {m["size_gb"]} GB download, {e(m["license"])} licence</p>{note}</div>{button}</article>')


for m in cfg["models"]:
    path = ROOT / "notebooks" / (m["id"] + ".ipynb")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(notebook(m), indent=1, ensure_ascii=False) + "\n", "utf-8")
    print("wrote", path.relative_to(ROOT))
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs/index.html").write_text(
    site.replace("__SITE__", html.escape(cfg["site_name"])).replace("__CARDS__", "\n".join(map(card, cfg["models"]))), "utf-8")
print("wrote docs/index.html")
