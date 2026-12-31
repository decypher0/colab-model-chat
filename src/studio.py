# Voice and picture models. src/common.py comes before this in the notebook.
KIND = MODEL["kind"]  # speak, clone, listen or draw
MODEL_FILE = MODEL["id"]
RESULTS_FILE = WORK + "/results-" + MODEL["id"] + ".json"
INPUTS = WORK + "/inputs"
OUTPUTS = WORK + "/results"
MAX_RESULTS = 40
MAX_UPLOAD = 50_000_000
MAX_LETTERS = MODEL.get("max_letters", 3000)  # of text to speak at once
BACKEND = os.environ.get("CMC_BACKEND", "cuda")

AUDIO = "https://github.com/0xShug0/audio.cpp/releases/download/"
# Each engine: its folder, its download and checksum, and Nvidia's libraries for when Colab has another version of them.
# The second one is only used when the first can't be downloaded or doesn't start.
AUDIO_ENGINES = [
    ("engine-voice", AUDIO + "v0.9.10-preview/audio-v0.9.10-preview-bin-ubuntu-x64-cuda13.0-colab.tar.gz",
     "16c62af3be6266df81f77de6e57d9d696676a079831cf5a5a356f826d4d6dcc5",
     AUDIO + "v0.9.10-preview/audio-v0.9.10-preview-cudart-ubuntu-x64-cuda13.3.tar.gz"),
    ("engine-voice-2", AUDIO + "v0.9.9/audio-v0.9.9-bin-ubuntu-x64-cuda12.8-colab.tar.gz",
     "75d16b23bbfa6deca87ce5c9ca3933cf97831f0bbd7b6ea8738feb8b5e078312",
     AUDIO + "v0.9.9/audio-v0.9.9-cudart-ubuntu-x64-cuda12.8.tar.gz")]
IMAGE_ENGINES = [
    ("engine-image", "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1352-400a530/"
     "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
     "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef", None)]
ENGINE = {"health": "/sdcpp/v1/capabilities" if KIND == "draw" else "/health",
          "program": "sd-server" if KIND == "draw" else "audiocpp_server",
          "builds": IMAGE_ENGINES if KIND == "draw" else AUDIO_ENGINES}
# Kokoro needs eSpeak to know how words sound. It is unpacked in its own folder and never installed.
ESPEAK_URL = ("https://files.pythonhosted.org/packages/de/1e/25ec5ab07528c0fbb215a61800a38eca05c8a99445515a02d7fa5debcb32/"
              "espeakng_loader-0.2.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
ESPEAK_SHA256 = "08721baf27d13d461f6be6eed9a65277e70d68234ff484fd8b9897b222cdcb6d"


# ---- Getting the engine and the model ready
def unpack(url, sha, folder, label):
    """Download an archive, check it, and unpack it."""
    path = os.path.join(folder, url.rsplit("/", 1)[1])
    download(url, path, label)
    if sha:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while block := f.read(16 << 20):
                digest.update(block)
        if digest.hexdigest() != sha:
            os.remove(path)
            raise OSError("the download does not match its checksum")
    if path.endswith(".tar.gz"):
        with tarfile.open(path) as t:
            t.extractall(folder, filter="data")
    else:
        with zipfile.ZipFile(path) as z:
            for i in z.infolist():
                target = z.extract(i, folder)
                if i.external_attr >> 16 & 0o170000 == 0o120000:  # Python writes a link as a small text file, so make it a link
                    with open(target) as f:
                        points_to = f.read()
                    if "/" in points_to:
                        raise OSError("the archive has an unexpected link")
                    os.remove(target)
                    os.symlink(points_to, target)
    os.remove(path)


def missing_libraries(home, binary):
    libs = {os.path.dirname(p) for p in glob.glob(home + "/**/*.so*", recursive=True)}
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*sorted(libs), os.environ.get("LD_LIBRARY_PATH", "")]).strip(":")}
    files = [binary, *glob.glob(home + "/**/*.so", recursive=True)]
    out = subprocess.run(["ldd", *files], capture_output=True, text=True, env=env)
    return sorted({line.split()[0] for line in out.stdout.splitlines() if "not found" in line})


def get_engine(folder, url, sha, cuda):
    home = f"{WORK}/{folder}"
    find = lambda place: glob.glob(f"{place}/**/{ENGINE['program']}", recursive=True)
    if not find(home):
        say("Downloading the engine that runs the model...")
        tmp = home + ".tmp"
        os.makedirs(tmp, exist_ok=True)
        unpack(url, sha, tmp, "Engine")
        os.chmod(find(tmp)[0], 0o755)
        if cuda and any(re.match("lib(cublas|cudart|cufft)", name) for name in missing_libraries(tmp, find(tmp)[0])):
            say("Downloading Nvidia's libraries for it...")
            unpack(cuda, None, tmp, "Libraries")
        os.rename(tmp, home)
    return home, find(home)[0]


def espeak():
    folder = WORK + "/espeak"
    if not os.path.exists(folder):
        tmp = folder + ".tmp"
        os.makedirs(tmp, exist_ok=True)
        unpack(ESPEAK_URL, ESPEAK_SHA256, tmp, "Pronunciation")
        os.rename(tmp, folder)
    home = folder + "/espeakng_loader"
    return {"LD_LIBRARY_PATH": home + ":" + libraries(), "ESPEAK_DATA_PATH": home + "/espeak-ng-data"}


def libraries():
    """Where Colab's own PyTorch keeps the one Nvidia library (NCCL) that the engine's download leaves out."""
    return ":".join([*glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/nccl/lib"), os.environ.get("LD_LIBRARY_PATH", "")]).strip(":")


def local(item):
    return WORK + "/models/" + file_name(item)


def engine_command(binary):
    port = URL.rsplit(":", 1)[1]
    if KIND == "draw":
        os.makedirs(WORK + "/empty", exist_ok=True)
        args = [binary, "--listen-port", port, "--model-dir", WORK + "/empty", "--output-dir", WORK + "/empty", "--eager-load"]
        for f in MODEL["files"]:
            args += [f["flag"], local(f)]
        return args
    entry = {"family": MODEL["family"], "task": MODEL["task"], "mode": "offline"}
    models = ([{"id": p["id"], "path": local(p), **entry} for p in MODEL["packs"]] if "packs" in MODEL
              else [{"id": "model", "path": local(MODEL["files"][0]), **entry}])
    config = {"host": "127.0.0.1", "port": int(port), "backend": BACKEND, "threads": os.cpu_count() or 2,
              "lazy_load": "packs" in MODEL, "max_loaded_models": 1, "models": models}
    save(WORK + "/voice.json", config)
    return [binary, "--config", WORK + "/voice.json", "--no-ui"]


def free_port():
    """A new port each time, because one that a stopped engine used can stay blocked for a minute."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_studio():
    global URL
    problem = ""
    for n, build in enumerate(ENGINE["builds"]):
        if n:
            say("That engine did not work here. Trying the other one...")
        try:
            home, binary = get_engine(*build)
            extra = espeak() if MODEL.get("family") == "kokoro_tts" else {"LD_LIBRARY_PATH": libraries()}
            say("Loading the model onto the GPU...")
            URL = f"http://127.0.0.1:{free_port()}"
            problem = start_engine(engine_command(binary), home, extra)
        except (OSError, SystemExit, tarfile.TarError, zipfile.BadZipFile) as e:
            problem = str(e).strip()
        if problem is None:
            return
    stop_with("The model did not start. Click Run all to try once more.\nDetails:\n" + problem)


# ---- Sound in and out
def to_wav(source, rate, longest):
    """Any recording as a plain WAV file. Returns its path."""
    target = source + f".{rate}.wav"
    run = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", source, "-vn", "-t", str(longest), "-ac", "1", "-ar", str(rate),
                          "-c:a", "pcm_s16le", target], capture_output=True, text=True, timeout=600)
    if run.returncode != 0 or not os.path.exists(target) or os.path.getsize(target) < 1000:
        raise ValueError("No sound could be read from that file. Try an MP3, WAV, M4A, OGG, or a video with sound.")
    return target


def seconds(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def cut_sound(path, longest=28):
    """Cut a long recording at its quietest moments. Gives the start in seconds and the path of each part."""
    import numpy
    with wave.open(path) as w:
        rate, sound = w.getframerate(), numpy.frombuffer(w.readframes(w.getnframes()), numpy.int16)
    at, n, step = 0, 0, rate // 10
    while at < len(sound):
        end = min(len(sound), at + longest * rate)
        if end < len(sound):
            start = end - 10 * rate
            loud = numpy.abs(sound[start:end].astype(numpy.int32)).reshape(-1, step).mean(axis=1)
            end = start + int(numpy.convolve(loud, numpy.ones(3), "same")[1:-1].argmin() + 1) * step + step // 2
        part = f"{path}.{n}.wav"
        with wave.open(part, "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", ""))
            out.writeframes(sound[at:end].tobytes())
        yield at / rate, part, len(sound) / rate
        os.remove(part)
        at, n = end, n + 1


def cut_text(text, longest):
    """Cut a long text into parts the voice can say in one breath, at the ends of sentences where possible."""
    parts = []
    for piece in re.findall(r".*?(?:[.!?…](?=\s)|[。！？।॥؟]|\n|$)", text, re.S):
        piece = " ".join(piece.split())
        while len(piece) > longest:
            space = max(piece.rfind(c, 0, longest) for c in " ,;，、")
            space = space + 1 if space > longest // 3 else longest
            parts.append(piece[:space].strip())
            piece = piece[space:].strip()
        if piece and parts and len(parts[-1]) + len(piece) < longest:
            parts[-1] += " " + piece
        elif piece:
            parts.append(piece)
    return [p for p in parts if re.search(r"\w", p)]


def join_sound(parts, target):
    """One WAV from several, with a short pause between them."""
    with wave.open(target, "wb") as out:
        for n, data in enumerate(parts):
            with wave.open(io.BytesIO(data)) as w:
                if n == 0:
                    out.setparams(w.getparams())
                else:
                    out.writeframes(b"\0" * (int(w.getframerate() * 0.2) * w.getsampwidth() * w.getnchannels()))
                out.writeframes(w.readframes(w.getnframes()))


# ---- Jobs. They run beside the page, one at a time, so a slow one never freezes it.
lock = threading.RLock()
results = load(RESULTS_FILE)
inputs = {}   # what the visitor uploaded, by number
job = {"id": 0, "done": True}


class Stopped(Exception):
    pass


def ask_engine(path, body):
    try:
        return post(path, body, timeout=900)
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            text = json.loads(text)
            text = text.get("error", text)
            text = text.get("message", text) if isinstance(text, dict) else text
        except ValueError:
            pass
        raise ValueError("The model could not do that. " + str(text)[:300])


def step(j, text):
    if j["stop"]:
        raise Stopped
    j["step"] = text


def recording(want, longest, rate):
    f = inputs.get(want.get("sound"))
    if not f or f["got"] < f["size"]:
        raise ValueError("Add a recording first.")
    return to_wav(f["path"], rate, longest)


def speak(j, want):
    text = want["text"].strip()
    if not text:
        raise ValueError("Type something for it to say.")
    if len(text) > MAX_LETTERS:
        raise ValueError(f"That text has {len(text):,} letters. Up to {MAX_LETTERS:,} work at a time.")
    body = {"model": "model", **{k: want[k] for k in ("voice", "language", "speed", "instruct") if want.get(k)}}
    if KIND == "clone":
        if not want.get("allowed"):
            raise ValueError("Tick the box to confirm that you may use this voice.")
        step(j, "Listening to the recording...")
        body["voice_ref"] = recording(want, MODEL.get("longest_sample", 15), 24000)
        if seconds(body["voice_ref"]) < 3:
            raise ValueError("That recording is too short. Use 5 to 15 seconds of clear speech.")
        if MODEL.get("wants_words"):
            words = " ".join(want.get("words", "").split())
            body.update({"reference_text": words} if words else {"options": {"x_vector_only_mode": True}})
    if MODEL.get("max_tokens"):
        body["options"] = {**body.get("options", {}), "max_tokens": MODEL["max_tokens"]}
    if MODEL.get("needs_instruct") and not want.get("instruct", "").strip():
        raise ValueError("Describe the voice first.")
    parts, sound = cut_text(text, MODEL.get("part", 280)), []
    if not parts:
        raise ValueError("There are no words in that text.")
    for n, part in enumerate(parts, 1):
        step(j, f"Speaking part {n} of {len(parts)}..." if len(parts) > 1 else "Speaking...")
        with ask_engine("/v1/audio/speech", {**body, "input": part}) as r:
            sound.append(r.read())
    step(j, "Finishing...")
    name = f"{j['id']}.wav"
    join_sound(sound, f"{OUTPUTS}/{name}")
    return {"type": "sound", "file": name, "title": text[:200]}


def listen(j, want):
    f = inputs.get(want.get("sound"))
    step(j, "Reading the recording...")
    path = recording(want, 3 * 3600, 16000)
    model, language = "model", want.get("language", "")
    if "packs" in MODEL:
        pack = next(p for p in MODEL["packs"] if language in p["languages"])
        model = pack["id"]
        if not os.path.exists(local(pack)):
            step(j, "Downloading this language...")
            try:
                fetch_model(None, {**pack, "name": MODEL["name"]})
            except SystemExit:
                raise ValueError("This language could not be downloaded. Try again.")
    lines = []
    for start, part, total in cut_sound(path):
        step(j, "Writing it down..." if total < 30 else f"Writing it down, {int(start / total * 100)}%...")
        with ask_engine("/v1/audio/transcriptions", {"model": model, "audio": part, **({"language": language} if language else {})}) as r:
            words = json.load(r).get("text", "").strip()
        if words:
            lines.append(words)
        j["text"] = " ".join(lines)
    if not lines:
        raise ValueError("No words were heard. Check that the language is right.")
    return {"type": "text", "text": " ".join(lines), "title": f["name"]}


def draw(j, want):
    if not want["text"].strip():
        raise ValueError("Describe the picture first.")
    width, height = MODEL["shapes"].get(want.get("shape"), list(MODEL["shapes"].values())[0])
    body = {"prompt": want["text"].strip()[:2000], "negative_prompt": want.get("avoid", "").strip()[:1000], "width": width, "height": height,
            "seed": int.from_bytes(os.urandom(4), "big") >> 1, "output_format": "png",
            "sample_params": {"sample_steps": MODEL["steps"], "guidance": {"txt_cfg": MODEL["cfg"]}}}
    if MODEL.get("edits") and (f := inputs.get(want.get("picture"))):
        if f["got"] < f["size"]:
            raise ValueError("The picture is still being sent. Try again in a moment.")
        small = f["path"] + ".png"  # large photos would not fit the GPU
        run = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", f["path"], "-frames:v", "1", "-vf",
                              "scale='min(1024,iw)':'min(1024,ih)':force_original_aspect_ratio=decrease", small], capture_output=True, timeout=120)
        if run.returncode != 0:
            raise ValueError("That picture could not be opened. Try a JPG or PNG.")
        with open(small, "rb") as p:
            body["ref_images"] = [base64.b64encode(p.read()).decode()]
    step(j, "Starting...")
    with ask_engine("/sdcpp/v1/img_gen", body) as r:
        engine_id = json.load(r)["id"]
    while True:
        with urllib.request.urlopen(f"{URL}/sdcpp/v1/jobs/{engine_id}", timeout=60) as r:
            now = json.load(r)
        if now["status"] in ("completed", "failed", "cancelled"):
            break
        if j["stop"]:
            post(f"/sdcpp/v1/jobs/{engine_id}/cancel", {}, timeout=30).close()
            raise Stopped
        at = now.get("progress") or {}
        j["step"] = (f"Drawing, step {at['completed']} of {at['total']}..." if at.get("stage") == "sampling" and at.get("total")
                     else "Finishing the picture..." if "decod" in str(at.get("stage")) else "Reading your description...")
        time.sleep(0.5)
    if now["status"] != "completed":
        error = now.get("error")
        raise ValueError("The picture could not be made. " + str(error.get("message", error) if isinstance(error, dict) else error or "")[:300])
    name = f"{j['id']}.png"
    with open(f"{OUTPUTS}/{name}", "wb") as f:
        f.write(base64.b64decode(now["result"]["images"][0]["b64_json"]))
    return {"type": "picture", "file": name, "title": want["text"].strip()[:200]}


def work(j, want):
    try:
        made = {"speak": speak, "clone": speak, "listen": listen, "draw": draw}[KIND](j, want)
        if j["stop"]:
            raise Stopped
        with lock:
            results.insert(0, {"id": j["id"], **made})
            for old in results[MAX_RESULTS:]:
                forget(old)
            del results[MAX_RESULTS:]
            save(RESULTS_FILE, results)
        j["result"] = results[0]
    except Stopped:
        j["stopped"] = True
    except ValueError as e:
        j["error"] = str(e)
    except (OSError, EOFError, wave.Error) as e:
        j["error"] = ("The model has stopped. Click Run all to start it again." if not healthy()
                      else f"That did not work. Try again. ({type(e).__name__})")
    except Exception as e:
        j["error"] = f"That did not work. Try again. ({type(e).__name__})"
    finally:
        j["done"] = True


def forget(result):
    if result.get("file"):
        try:
            os.remove(f"{OUTPUTS}/{result['file']}")
        except OSError:
            pass


# ---- What the page can ask for
def reply(value):
    from IPython.display import JSON
    return JSON(value)


def on_hello():
    return reply({"ready": healthy(), "results": results, "job": 0 if job["done"] else job["id"]})


def on_upload(name, size):
    if not 0 < size <= MAX_UPLOAD:
        return reply({"error": f"Files can be up to {MAX_UPLOAD // 1_000_000} MB." if size else "This file is empty."})
    number = time.time_ns() // 1000
    f = {"name": " ".join(str(name).split())[-120:], "size": size, "got": 0, "path": f"{INPUTS}/{number}"}
    open(f["path"], "wb").close()
    inputs[number] = f
    return reply({"id": number})


def on_piece(number, position, data):
    f = inputs.get(number)
    if f is None:
        return reply({"gone": True})
    piece = base64.b64decode(data)
    with lock:
        with open(f["path"], "r+b") as out:
            out.seek(position)
            out.write(piece)
        f["got"] += len(piece)
    return reply({"ok": True})


def on_make(want):
    global job
    with lock:
        if not job["done"]:
            return reply({"error": "The last one is still being made. Give it a moment."})
        job = {"id": time.time_ns() // 1000, "done": False, "stop": False, "step": "Starting...", "text": ""}
        threading.Thread(target=work, args=(job, json.loads(want)), daemon=True).start()
        return reply({"id": job["id"]})


def on_poll(number):
    if job["id"] != number:
        return reply({"gone": True})
    return reply({k: v for k, v in job.items() if k != "stop"})


def on_stop(number):
    if job["id"] == number:
        job["stop"] = True
    return reply({})


def on_take(number, position):
    """A result in pieces small enough for Colab to pass to the page."""
    r = next((r for r in results if r["id"] == number and r.get("file")), None)
    path = r and f"{OUTPUTS}/{r['file']}"
    if not path or not os.path.exists(path):
        return reply({"gone": True})
    with open(path, "rb") as f:
        f.seek(int(position))
        return reply({"size": os.path.getsize(path), "data": base64.b64encode(f.read(512 * 1024)).decode()})


def on_remove(number):
    with lock:
        for r in [r for r in results if r["id"] == number]:
            forget(r)
            results.remove(r)
        save(RESULTS_FILE, results)
    return reply({})


def main():
    from google.colab import output
    from IPython.display import HTML, clear_output, display
    global URL
    URL = engine_record().get("url", URL)
    for folder in (WORK, INPUTS, OUTPUTS):
        os.makedirs(folder, exist_ok=True)
    folder = connect_drive()
    files = [{"name": MODEL["name"], **f} for f in MODEL.get("files", [])]
    if engine_ready():
        say("The model is still running. Opening it...")
    else:
        check_gpu()
        for f in files:
            fetch_model(folder, f)
        start_studio()
    drive_note = ""
    if KEEP_IN_DRIVE and files:
        notes = [keep_in_drive(folder, f) for f in files] if folder else ["Google Drive was not connected, so the model was not kept there."]
        drive_note = "\n".join(dict.fromkeys(notes))
    for name, function in {"hello": on_hello, "upload": on_upload, "piece": on_piece, "make": on_make, "poll": on_poll,
                           "stop": on_stop, "take": on_take, "remove": on_remove}.items():
        output.register_callback("cmc." + name, function)
    clear_output()
    about = {k: MODEL[k] for k in ("kind", "name", "purpose", "note", "languages", "voices", "speed", "instruct", "needs_instruct", "wants_words",
                                   "shapes", "avoids", "edits", "starters", "max_letters") if k in MODEL}
    display(HTML(CHAT_HTML.replace("__MODEL__", json.dumps(about).replace("<", "\\u003c"))))
    if drive_note:
        say(drive_note)


main()
