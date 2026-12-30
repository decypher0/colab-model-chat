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
             "When the session ends, the chat and the download are gone.")
    if m["note"]:
        intro += f"\n\n**Please note:** {m['note']}"
    model = dict(m)
    if "template" in m:  # for model files that ship without their own chat template
        model["template"] = (ROOT / "src/templates" / m["template"]).read_text("utf-8")
    code = ("# @title Start the chat { display-mode: \"form\" }\n"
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
