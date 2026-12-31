# Uses only what Python and Colab already include. Never pip install here: it can break Colab's own packages.
import ast, base64, csv, difflib, glob, hashlib, io, json, os, re, shutil, signal, socket, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request, wave, zipfile
import xml.etree.ElementTree as ET

WORK = os.environ.get("CMC_WORK", "/content/colab-model-chat")
URL = "http://127.0.0.1:8177"  # only reachable inside this Colab machine
DRIVE = os.environ.get("CMC_DRIVE", "/content/drive/MyDrive")


def file_name(item):
    return item.get("save_as", item["file"])  # two makers can use the same file name


def file_url(item):
    return f"https://huggingface.co/{item['repo']}/resolve/main/{item['file']}"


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


def online_size(item):
    """The exact size of the model file online, or None if that can't be checked."""
    try:
        req = urllib.request.Request(file_url(item), method="HEAD")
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


def fetch_model(folder, item):
    path = WORK + "/models/" + file_name(item)
    if os.path.exists(path):
        say("The model is already in this Colab session. No download needed.")
        return path
    saved = folder and os.path.join(folder, file_name(item))
    if saved and os.path.exists(saved):
        if os.path.getsize(saved) == (online_size(item) or os.path.getsize(saved)):
            say("Copying the model from your Google Drive. No download needed...")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                copy_file(saved, path, "Copy from Drive")
                return path
            except OSError as e:
                say(f"The copy in Google Drive could not be read, so the model will be downloaded. ({e})")
        else:
            say("The copy in Google Drive is incomplete or out of date, so the model will be downloaded.")
    say(f"Downloading {item['name']} (about {item['size_gb']} GB). This usually takes a few minutes. Keep this tab open...")
    download(file_url(item), path, "Model")
    return path


def keep_in_drive(folder, item):
    """Returns a line to show under the chat."""
    path, saved = WORK + "/models/" + file_name(item), os.path.join(folder, file_name(item))
    size = os.path.getsize(path)
    if os.path.exists(saved) and os.path.getsize(saved) == size:
        return "The model is in your Google Drive, in the folder Colab Model Chat."
    try:
        if shutil.disk_usage(DRIVE).free < size:
            return f"The model was not kept in Google Drive: it needs {size / 1e9:.1f} GB of free space there."
        say("Saving the model to your Google Drive...")
        copy_file(path, saved, "Save to Drive")
    except OSError as e:
        return f"The model could not be saved to Google Drive ({e}). It still works."
    return ("Google Drive is now uploading the model in the background. Keep this session open for several minutes so it can finish. "
            "It will be in the folder Colab Model Chat, which you can delete at any time.")


def healthy():
    try:
        with urllib.request.urlopen(URL + ENGINE["health"], timeout=3) as r:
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
    return healthy() and engine_record().get("model") == MODEL_FILE


def stop_old_engine():
    """Clear out an engine left half-started, stuck, or running another model, so it frees the GPU."""
    pid = engine_record().get("pid")
    for _ in range(50):
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                if not re.search("llama-server|audiocpp_server|sd-server", f.read()):
                    return
            os.kill(pid, signal.SIGKILL)
        except OSError:
            return
        time.sleep(0.2)


def start_engine(args, home, extra=None):
    """Returns None once the engine answers, or the last lines of its log."""
    stop_old_engine()
    env = {**os.environ, **(extra or {})}
    libs = {os.path.dirname(p) for p in glob.glob(home + "/**/*.so*", recursive=True)}
    env["LD_LIBRARY_PATH"] = ":".join(sorted(libs) + [env.get("LD_LIBRARY_PATH", "")]).strip(":")
    log_path = WORK + "/engine.log"
    with open(log_path, "w") as log:
        # Its own session, so stopping the cell or restarting Python does not take the loaded model down.
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    with open(WORK + "/engine.json", "w") as f:
        json.dump({"pid": proc.pid, "model": MODEL_FILE, "url": URL}, f)
    for _ in range(300):
        if healthy():
            return None
        if proc.poll() is not None:
            break
        time.sleep(1)
    proc.kill()
    with open(log_path, errors="replace") as f:
        return "".join(f.readlines()[-25:])


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def load(path, empty=list):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return empty()


def save(path, value):
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass  # the chat still works, it just can't be restored later
