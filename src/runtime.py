# Uses only what Python and Colab already include. Never pip install here: it can break Colab's own packages.
import glob, json, os, shutil, subprocess, tarfile, threading, time, urllib.error, urllib.request

LLAMA = "b12939"  # llama.cpp release this notebook was written for
WORK = os.environ.get("CMC_WORK", "/content/colab-model-chat")
URL = "http://127.0.0.1:8177"  # only reachable inside this Colab machine
MAX_REPLY = 4096


def say(text):
    print(text, flush=True)


def stop_with(text):
    raise SystemExit("\n" + text)


def check_gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True)
    except FileNotFoundError:
        out = None
    if out is None or out.returncode != 0:
        stop_with("No GPU found. In the menu choose Runtime > Change runtime type > T4 GPU > Save, "
                  "then click Run all again. If Colab offers no GPU, its free quota is used up for now; try later.")
    say("GPU: " + out.stdout.strip())


def download(url, path, label):
    """Download with progress. A dropped or stalled connection resumes by itself."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    problem = ""
    for attempt in range(6):
        if attempt:
            say(f"{label}: connection problem, trying again ({attempt} of 5)...")
            time.sleep(2 * attempt)
        curl = subprocess.Popen(["curl", "-fsSL", "-C", "-", "--connect-timeout", "20", "--speed-limit", "10000",
                                 "--speed-time", "30", "-o", part, url], stderr=subprocess.PIPE, text=True)
        while True:
            try:
                problem = curl.communicate(timeout=10)[1].strip()
                break
            except subprocess.TimeoutExpired:
                if os.path.exists(part):
                    say(f"{label}: {os.path.getsize(part) / 1e9:.1f} GB so far")
        if curl.returncode == 0:
            os.rename(part, path)
            return
        if curl.returncode in (22, 33) and os.path.exists(part):
            os.remove(part)  # the server refused to resume, so start this file again
    stop_with(f"{label} could not be downloaded. Check your connection and click Run all again.\nDetails: {problem}")


def fetch_engine():
    found = glob.glob(WORK + "/engine/**/llama-server", recursive=True)
    if found:
        return found[0]
    say("Downloading the chat engine (llama.cpp)...")
    tmp = WORK + "/engine.tmp"
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}/"
    build = f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    for name in (build, "cudart-" + build):
        path = os.path.join(tmp, name)
        download(base + name, path, "Chat engine")
        with tarfile.open(path) as t:
            t.extractall(tmp, filter="data")
    for name in (build, "cudart-" + build):
        os.remove(os.path.join(tmp, name))
    os.rename(tmp, WORK + "/engine")
    return glob.glob(WORK + "/engine/**/llama-server", recursive=True)[0]


def fetch_model():
    path = WORK + "/models/" + MODEL["file"]
    say(f"Downloading {MODEL['name']} (about {MODEL['size_gb']} GB). This usually takes a few minutes...")
    download(f"https://huggingface.co/{MODEL['repo']}/resolve/main/{MODEL['file']}", path, "Model")
    return path


def healthy():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def start_engine(binary, model_path):
    if healthy():
        return
    say("Loading the model onto the GPU...")
    env = dict(os.environ)
    libs = {os.path.dirname(p) for p in glob.glob(WORK + "/engine/**/*.so*", recursive=True)}
    env["LD_LIBRARY_PATH"] = ":".join(sorted(libs) + [env.get("LD_LIBRARY_PATH", "")]).strip(":")
    args = [binary, "-m", model_path, "--host", "127.0.0.1", "--port", URL.rsplit(":", 1)[1],
            "-ngl", "99", "-c", str(MODEL["context"]), "-np", "1", "--jinja", "--no-ui"]
    if "template" in MODEL:
        with open(WORK + "/template.jinja", "w", encoding="utf-8") as f:
            f.write(MODEL["template"])
        args += ["--chat-template-file", WORK + "/template.jinja"]
    log_path = WORK + "/engine.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(300):
        if healthy():
            return
        if proc.poll() is not None:
            break
        time.sleep(1)
    proc.kill()
    with open(log_path, errors="replace") as f:
        stop_with("The model did not start. Last lines of its log:\n" + "".join(f.readlines()[-25:]))


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def fit(messages):
    """Drop the oldest messages when the chat no longer fits in the model's memory."""
    budget = MODEL["context"] - MAX_REPLY - 512
    kept = []
    for m in reversed(messages):
        with post("/tokenize", {"content": m["content"]}) as r:
            budget -= len(json.load(r)["tokens"]) + 8
        if budget < 0:
            break
        kept.insert(0, m)
    if not kept:
        raise ValueError("That message is too long for this model. Please send a shorter one.")
    while kept[0]["role"] != "user":
        kept.pop(0)
    return kept, len(kept) < len(messages)


job = {"id": 0, "text": "", "thought": "", "done": True, "stop": False, "error": "", "trimmed": False}


def generate(j, messages, think):
    try:
        messages, j["trimmed"] = fit(messages)
        body = {"messages": [{"role": "system", "content": MODEL["system"]}] + messages,
                "stream": True, "max_tokens": MAX_REPLY, "temperature": 0.7, "top_p": 0.9}
        # Always say so: some models (Gemma 4) think by default when this is left out.
        body["chat_template_kwargs"] = {"enable_thinking": bool(think and MODEL["thinking"])}
        with post("/v1/chat/completions", body) as r:
            for raw in r:
                if j["stop"]:
                    break
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if "error" in data:
                    raise RuntimeError(data["error"].get("message", "unknown engine error"))
                for choice in data.get("choices", []):
                    delta = choice.get("delta", {})
                    j["thought"] += delta.get("reasoning_content") or ""
                    j["text"] += delta.get("content") or ""
    except urllib.error.HTTPError as e:
        j["error"] = "The model refused the request: " + e.read().decode("utf-8", "replace")[:300]
    except ValueError as e:
        j["error"] = str(e)
    except Exception as e:
        j["error"] = f"The model stopped answering ({e}). Click Run all at the top of the page to restart it."
    finally:
        j["done"] = True


def on_send(messages, think):
    from IPython.display import JSON
    global job
    job["stop"] = True  # a new message replaces any unfinished reply
    job = {"id": job["id"] + 1, "text": "", "thought": "", "done": False, "stop": False, "error": "", "trimmed": False}
    threading.Thread(target=generate, args=(job, json.loads(messages), bool(think)), daemon=True).start()
    return JSON({"id": job["id"]})


def on_poll(job_id, text_from, thought_from):
    from IPython.display import JSON
    j = job
    if j["id"] != job_id:
        return JSON({"text": "", "thought": "", "done": True, "error": "", "trimmed": False})
    done = j["done"]  # read first, so the last words are never missed
    return JSON({"text": j["text"][int(text_from):], "thought": j["thought"][int(thought_from):],
                 "done": done, "error": j["error"], "trimmed": j["trimmed"]})


def on_stop(job_id):
    from IPython.display import JSON
    if job["id"] == job_id:
        job["stop"] = True
    return JSON({"ok": True})


def main():
    from google.colab import output
    from IPython.display import HTML, clear_output, display
    os.makedirs(WORK, exist_ok=True)
    check_gpu()
    start_engine(fetch_engine(), fetch_model())
    output.register_callback("cmc.send", on_send)
    output.register_callback("cmc.poll", on_poll)
    output.register_callback("cmc.stop", on_stop)
    clear_output()
    shown = {k: MODEL[k] for k in ("name", "purpose", "thinking", "starters", "note")}
    display(HTML(CHAT_HTML.replace("__MODEL__", json.dumps(shown).replace("<", "\\u003c"))))


main()
