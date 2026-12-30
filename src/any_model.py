import re


def read_code(code):
    """Turn the setup code copied from the website into the settings the chat needs."""
    m = re.fullmatch(r"([\w.-]+/[\w.-]+)/([\w.-]+\.gguf) \| ([\w ]+) \| ([\d.]+) GB( \| can think)?", code.strip())
    if not m:
        raise SystemExit("\nPaste the setup code into the SETUP_CODE box above, then click Run all again.\n"
                         f"To get a code, pick a model at {SITE} and click Set it up.")
    repo, file, purpose, size, thinks = m.groups()
    use = PURPOSES.get(purpose) or PURPOSES["Everyday chat"]
    name = re.sub(r"[-_.]+q4_k_m$", "", file[:-5], flags=re.I).replace("-", " ").replace("_", " ")
    save_as = repo.replace("/", "--") + "--" + file
    return {"id": save_as[:-5], "purpose": purpose, "name": name, "repo": repo, "file": file, "save_as": save_as,
            "size_gb": float(size), "context": 16384, "thinking": bool(thinks), "note": "", **use}


MODEL = read_code(SETUP_CODE)
