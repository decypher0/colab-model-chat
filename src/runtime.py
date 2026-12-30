# Uses only what Python and Colab already include. Never pip install here: it can break Colab's own packages.
import glob, json, os, shutil, signal, subprocess, tarfile, threading, time, urllib.error, urllib.request

LLAMA = "b12939"  # llama.cpp release this notebook was written for
WORK = os.environ.get("CMC_WORK", "/content/colab-model-chat")
URL = "http://127.0.0.1:8177"  # only reachable inside this Colab machine
MAX_REPLY = 4096
DRIVE = os.environ.get("CMC_DRIVE", "/content/drive/MyDrive")
FILE = MODEL.get("save_as", MODEL["file"])  # two makers can use the same file name
MODEL_URL = f"https://huggingface.co/{MODEL['repo']}/resolve/main/{MODEL['file']}"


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
        try:
            while True:
                try:
                    problem = curl.communicate(timeout=10)[1].strip()
                    break
                except subprocess.TimeoutExpired:
                    if os.path.exists(part):
                        say(f"{label}: {os.path.getsize(part) / 1e9:.1f} GB so far")
        finally:
            curl.kill()  # if the cell is interrupted, do not leave a second writer behind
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


def connect_drive():
    """Returns the folder for saved models, or None. Drive is only a convenience, so a problem never stops the chat."""
    if not KEEP_IN_DRIVE:
        return None
    say("Connecting Google Drive. Colab may ask for your permission...")
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        folder = DRIVE + "/Colab Model Chat"
        os.makedirs(folder, exist_ok=True)
        return folder
    except Exception as e:
        say(f"Google Drive was not connected, so the model will not be kept there. ({e})")
        return None


def model_size():
    """The exact size of the model file online, or None if that can't be checked."""
    try:
        req = urllib.request.Request(MODEL_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as r:
            return int(r.headers["Content-Length"])
    except (OSError, TypeError, ValueError):
        return None


def copy_file(source, target, label):
    """Copy under a temporary name, so an interrupted copy is never mistaken for a whole model."""
    part = target + ".part"
    try:
        with open(source, "rb") as a, open(part, "wb") as b:
            shown = time.time()
            while block := a.read(16 << 20):
                b.write(block)
                if time.time() - shown > 10:
                    say(f"{label}: {b.tell() / 1e9:.1f} GB so far")
                    shown = time.time()
        if os.path.getsize(part) != os.path.getsize(source):
            raise OSError("the copy is incomplete")
        os.replace(part, target)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise


def fetch_model(folder):
    path = WORK + "/models/" + FILE
    if os.path.exists(path):
        say("The model is already in this Colab session. No download needed.")
        return path
    saved = folder and os.path.join(folder, FILE)
    if saved and os.path.exists(saved):
        if os.path.getsize(saved) == (model_size() or os.path.getsize(saved)):
            say("Copying the model from your Google Drive. No download needed...")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                copy_file(saved, path, "Copy from Drive")
                return path
            except OSError as e:
                say(f"The copy in Google Drive could not be read, so the model will be downloaded. ({e})")
        else:
            say("The copy in Google Drive is incomplete or out of date, so the model will be downloaded.")
    say(f"Downloading {MODEL['name']} (about {MODEL['size_gb']} GB). This usually takes a few minutes. Keep this tab open...")
    download(MODEL_URL, path, "Model")
    return path


def keep_in_drive(folder, path):
    """Returns a line to show under the chat."""
    saved = os.path.join(folder, FILE)
    size = os.path.getsize(path)
    if os.path.exists(saved) and os.path.getsize(saved) == size:
        return "The model is in your Google Drive, in the folder Colab Model Chat."
    try:
        if shutil.disk_usage(DRIVE).free < size:
            return f"The model was not kept in Google Drive: it needs {size / 1e9:.1f} GB of free space there."
        say("Saving the model to your Google Drive...")
        copy_file(path, saved, "Save to Drive")
    except OSError as e:
        return f"The model could not be saved to Google Drive ({e}). The chat still works."
    return ("Google Drive is now uploading the model in the background. Keep this session open for several minutes so it can finish. "
            "It will be in the folder Colab Model Chat, which you can delete at any time.")


def healthy():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def engine_record():
    try:
        with open(WORK + "/engine.json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def engine_ready():
    return healthy() and engine_record().get("model") == FILE


def stop_old_engine():
    """Clear out an engine left half-started, stuck, or running another model, so it frees the GPU."""
    pid = engine_record().get("pid")
    for _ in range(50):
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                if "llama-server" not in f.read():
                    return
            os.kill(pid, signal.SIGKILL)
        except OSError:
            return
        time.sleep(0.2)


def start_engine(binary, model_path):
    stop_old_engine()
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
        # Its own session, so stopping the cell or restarting Python does not take the loaded model down.
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    with open(WORK + "/engine.json", "w") as f:
        json.dump({"pid": proc.pid, "model": FILE}, f)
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


CHAT_FILE = WORK + "/chat-" + MODEL["id"] + ".json"
lock = threading.RLock()


def new_job(done=False):
    return {"id": time.time_ns() // 1000, "text": "", "thought": "", "done": done, "stop": False, "error": "", "trimmed": False}


def load_chat():
    try:
        with open(CHAT_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def save_chat():
    try:
        with open(CHAT_FILE + ".tmp", "w", encoding="utf-8") as f:
            json.dump(chat, f)
        os.replace(CHAT_FILE + ".tmp", CHAT_FILE)
    except OSError:
        pass  # the chat still works, it just can't be restored later


def finish(j):
    """Keep the conversation here too, so a refreshed page can get it back."""
    with lock:
        if j is job:
            if j["text"]:
                chat.append({"role": "assistant", "content": j["text"]})
            elif chat:
                chat.pop()  # an unanswered question goes back to the message box
            save_chat()
        j["done"] = True


# Click Run all runs this cell again: keep a reply that is still being written.
if "job" not in globals():
    job, chat = new_job(done=True), load_chat()
    if chat and chat[-1]["role"] == "user":
        chat.pop()  # Python restarted before this one was answered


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
        finish(j)


def on_hello():
    """What a page needs to show the chat again after a refresh or a lost connection."""
    from IPython.display import JSON
    ready = engine_ready()
    with lock:
        return JSON({"ready": ready, "messages": chat, "job": None if job["done"] else job["id"], "error": job["error"]})


def on_send(messages, think):
    from IPython.display import JSON
    global job, chat
    with lock:
        job["stop"] = True  # a new message replaces any unfinished reply
        job, chat = new_job(), json.loads(messages)
        save_chat()
        threading.Thread(target=generate, args=(job, list(chat), bool(think)), daemon=True).start()
        return JSON({"id": job["id"]})


def on_poll(job_id, text_from, thought_from):
    from IPython.display import JSON
    j = job
    if j["id"] != job_id:
        return JSON({"gone": True})
    done = j["done"]  # read first, so the last words are never missed
    return JSON({"text": j["text"][int(text_from):], "thought": j["thought"][int(thought_from):],
                 "done": done, "error": j["error"], "trimmed": j["trimmed"]})


def on_stop(job_id):
    from IPython.display import JSON
    if job["id"] == job_id:
        job["stop"] = True
    return JSON({"ok": True})


def on_reset():
    from IPython.display import JSON
    global job, chat
    with lock:
        job["stop"] = True
        job, chat = new_job(done=True), []
        save_chat()
    return JSON({"ok": True})


def main():
    from google.colab import output
    from IPython.display import HTML, clear_output, display
    os.makedirs(WORK, exist_ok=True)
    folder = connect_drive()
    path = WORK + "/models/" + FILE
    if engine_ready():
        say("The model is still running. Opening the chat...")
    else:
        check_gpu()
        path = fetch_model(folder)
        start_engine(fetch_engine(), path)
    drive_note = ""
    if KEEP_IN_DRIVE:
        drive_note = keep_in_drive(folder, path) if folder else "Google Drive was not connected, so the model was not kept there. The chat still works."
    for name, function in {"hello": on_hello, "send": on_send, "poll": on_poll, "stop": on_stop, "reset": on_reset}.items():
        output.register_callback("cmc." + name, function)
    clear_output()
    shown = {k: MODEL[k] for k in ("name", "purpose", "thinking", "starters", "note")}
    display(HTML(CHAT_HTML.replace("__MODEL__", json.dumps(shown).replace("<", "\\u003c"))))
    if drive_note:
        say(drive_note)


main()
