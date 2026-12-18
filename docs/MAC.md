# Parley on a Mac

How to run Parley on an Apple silicon Mac, set up by hand. It was done this way on a Mac mini (M4, 10 cores, 16 GB, macOS 15.6) on 2026-12-17. It needs no Homebrew, and sudo only for the last steps: starting at boot, and the power settings. Everything listens on 127.0.0.1, as on Linux.

Docker on a Mac runs Linux in a virtual machine, which gets no GPU. So the two parts that need one run on macOS itself:

| Part | Where it runs | Why |
|---|---|---|
| The chat model (llama.cpp, router mode) | macOS, on Metal | the GPU |
| The voice service (XTTS on the Apple GPU, `--device mps`) | macOS, in a Python environment of its own | 2.4 times faster than the voice container on the CPU |
| The brain | Docker, in Colima's VM | as on Linux; it needs only the CPU |
| Voice training (ParleyTrainer) | not on a Mac | it needs an NVIDIA GPU |

**What it gave**, with Gemma 4 12B (Q4_K_M) and XTTS (Claribel Dervla) on the 16 GB Mac mini:

| | Seconds per line | Speed (below 1 is faster than real time) | Memory |
|---|---|---|---|
| XTTS in Docker, on the CPU | 2.1–12.9 s | 1.39 | 3.0–3.1 GB |
| XTTS on macOS, on the CPU | 1.2–7.7 s | 0.80 | 2.3 GB |
| **XTTS on macOS, on the Apple GPU** | 1.4–4.6 s | **0.57** | 2.6–3.1 GB |
| Breeze on Metal (Gemma unloaded) | 1.5–9.4 s | 1.20–1.26 | 4.1 GB, 4.8 GB at most |

- **Gemma 4 12B on Metal** replies at 12.8 tokens a second and keeps about 8.7 GB, which macOS never swaps out.
- **Time to first audio** (`tools/e2e_turns.py --audio`, median of 3 replies): 13.1 s with the voice container, 5.2 s with the voice service on macOS. On an RTX 4070 Ti SUPER it is about 1 s.
- **Memory is the limit.** The 16 GB is shared by macOS, the GPU and the VM. With Gemma, XTTS and a 2 GB VM, memory pressure moves between normal and warning, and swap stays at about 190 MB.
- **Breeze works, but not beside a 12B model on 16 GB.** Beside Gemma 4 E4B it does (Breeze on the Mac, below).

**What doesn't work there:**
- `./ParleyServer.sh` and `charts/parley/files/llm.sh`: macOS's bash is 3.2, and they use bash 4, `ip route`, `sha256sum` and `/proc/meminfo`. Compose and llama.cpp are started as below instead.
- The Settings page's changes to llama.cpp (context, layers, quality): its flags are fixed in its LaunchDaemon.
- ParleyTrainer, which needs an NVIDIA GPU. The Mac copies the voices trained on another machine instead (Trained voices, below), and they speak on the Apple GPU: a trained voice loaded in 18 s and then took 2.75 s for 5 s of speech.
- Untried on a Mac: downloading the models there (everything was copied from another Parley machine), and the voice service's other engines (FastSpeech2, the models that need espeak-ng, the voice converters). The Settings page's changes do reach the voice service: it reads `data/overrides/voice` (`OVERRIDES_DIR`) and starts again by itself, checked with **Breeze voices**.

Throughout, `~/parley` is the repo, and the commands run as the account that will run Parley.

## 1. Tools, in the home folder

Every SHA-256 below is the one its project publishes.

| Tool | Version | SHA-256 |
|---|---|---|
| [uv](https://github.com/astral-sh/uv/releases/download/0.13.17/uv-aarch64-apple-darwin.tar.gz) | 0.13.17 | `12d7e5283a4107716389940d8b7b9eff3e5e8152edf3cf51b26d3a7b6736b4ab` |
| [Colima](https://github.com/abiosoft/colima/releases/download/v0.10.3/colima-Darwin-arm64) | 0.10.3 | `980ad8bf61a4ca370243f4cb41401a61276dcd2c2502bee7b9b86f9250169f34` |
| [Lima](https://github.com/lima-vm/lima/releases/download/v2.3.1/lima-2.3.1-Darwin-arm64.tar.gz) | 2.3.1 | `79d2b6c357cfd1c4a93ead440d7f545c5b5e159d1c2090c4a2b418cfa4198bc1` |
| [docker CLI](https://download.docker.com/mac/static/stable/aarch64/docker-29.10.2.tgz) | 29.10.2 | `d014808f55a299eb8f61c8c13c47fc673bf8092a92ff87c48b33dc975fe895f6` |
| [compose plugin](https://github.com/docker/compose/releases/download/v5.8.1/docker-compose-darwin-aarch64) | 5.8.1 | `775ddf9cfad37b21a29dd83707481d3806c2a83ed2139bc5f19543857d341d81` |
| [buildx plugin](https://github.com/docker/buildx/releases/download/v0.39.1/buildx-v0.39.1.darwin-arm64) | 0.39.1 | `7a7f10602f0826d36b046e8db012b4cbfaa4ba56f9d2a5d374fe5bb7ae864fc4` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/download/b13413/llama-b13413-bin-macos-arm64.tar.gz) | b13413 | `90c8f9424e4936a8277a5a9523ea711b665ded054f88229995ca2dc28145cd73` |

The Mac needs the Command Line Tools (`xcode-select --install`, if `git` isn't there yet).

```sh
mkdir -p ~/.local/bin ~/.local/src ~/.local/lima ~/.docker/cli-plugins ~/llama.cpp
cd ~/.local/src
dl() { curl -fsSL --retry 3 -o "$1" "$2" && echo "$3  $1" | shasum -a 256 -c; }
dl uv.tgz     https://github.com/astral-sh/uv/releases/download/0.13.17/uv-aarch64-apple-darwin.tar.gz 12d7e5283a4107716389940d8b7b9eff3e5e8152edf3cf51b26d3a7b6736b4ab
dl colima     https://github.com/abiosoft/colima/releases/download/v0.10.3/colima-Darwin-arm64 980ad8bf61a4ca370243f4cb41401a61276dcd2c2502bee7b9b86f9250169f34
dl lima.tgz   https://github.com/lima-vm/lima/releases/download/v2.3.1/lima-2.3.1-Darwin-arm64.tar.gz 79d2b6c357cfd1c4a93ead440d7f545c5b5e159d1c2090c4a2b418cfa4198bc1
dl docker.tgz https://download.docker.com/mac/static/stable/aarch64/docker-29.10.2.tgz d014808f55a299eb8f61c8c13c47fc673bf8092a92ff87c48b33dc975fe895f6
dl compose    https://github.com/docker/compose/releases/download/v5.8.1/docker-compose-darwin-aarch64 775ddf9cfad37b21a29dd83707481d3806c2a83ed2139bc5f19543857d341d81
dl buildx     https://github.com/docker/buildx/releases/download/v0.39.1/buildx-v0.39.1.darwin-arm64 7a7f10602f0826d36b046e8db012b4cbfaa4ba56f9d2a5d374fe5bb7ae864fc4
dl llama.tgz  https://github.com/ggml-org/llama.cpp/releases/download/b13413/llama-b13413-bin-macos-arm64.tar.gz 90c8f9424e4936a8277a5a9523ea711b665ded054f88229995ca2dc28145cd73

tar -xzf uv.tgz && install -m 755 uv-aarch64-apple-darwin/uv uv-aarch64-apple-darwin/uvx ~/.local/bin/
install -m 755 colima ~/.local/bin/colima
tar -xzf lima.tgz -C ~/.local/lima
tar -xzf docker.tgz && install -m 755 docker/docker ~/.local/bin/docker
install -m 755 compose ~/.docker/cli-plugins/docker-compose
install -m 755 buildx ~/.docker/cli-plugins/docker-buildx
tar -xzf llama.tgz -C ~/llama.cpp && ln -sfn llama-b13413 ~/llama.cpp/current

echo 'export PATH="$HOME/.local/bin:$HOME/.local/lima/bin:$PATH"' >> ~/.zshenv     # SSH sessions read it too
export PATH="$HOME/.local/bin:$HOME/.local/lima/bin:$PATH"
```

## 2. The repo and its folders

```sh
git clone <this repo> ~/parley && cd ~/parley
mkdir -p data models stt voice/models voice/voices voice/cache voice/certs
mkdir -p -m 700 data/overrides/voice data/overrides/llm
cp example.env .env
```

## 3. The models

**From another Parley machine** (what was done). macOS's rsync works with a Linux one. In that machine's repo:

```sh
rsync -a --partial models/gemma-4-12B-it-Q4_K_M.gguf you@mac:parley/models/
rsync -a stt/small.en you@mac:parley/stt/
cd <its voice folder>/models
rsync -a tts tts_cache you@mac:parley/voice/models/
cd huggingface/hub
rsync -a models--tts-hub--XTTS-v2/refs models--tts-hub--XTTS-v2/snapshots you@mac:parley/voice/models/huggingface/hub/models--tts-hub--XTTS-v2/
rsync -a -L models--tts-hub--XTTS-v2/blobs/ you@mac:parley/voice/models/huggingface/hub/models--tts-hub--XTTS-v2/blobs/
```

`-L` matters for `blobs/`: a newer Hugging Face cache keeps them as links to a store elsewhere, and a plain copy brings 772 KB of links instead of 2 GB.

**Or download them on the Mac** (untried there; the same sources as `./ParleyServer.sh`):

```sh
cd ~/parley
curl -fL -C - -o models/gemma-4-12B-it-Q4_K_M.gguf.part \
  https://huggingface.co/lmstudio-community/gemma-4-12B-it-GGUF/resolve/40b870babe39398ce917bbf4b4ff9b5a1f12710e/gemma-4-12B-it-Q4_K_M.gguf
echo "95d83ba36642b1f385fb906b5962a71763361be3bac930a709945f72d97473f8  models/gemma-4-12B-it-Q4_K_M.gguf.part" | shasum -a 256 -c \
  && mv models/gemma-4-12B-it-Q4_K_M.gguf.part models/gemma-4-12B-it-Q4_K_M.gguf
# after the brain image is built (step 6):
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/stt:/stt" parley-brain python -m parley.sttmodel fetch --dir /stt --model small.en
# XTTS: the voice service downloads it the first time it speaks
```

## 4. The chat model, on Metal

The compose `llm` service's flags, with the context and the layers fixed:

```sh
~/llama.cpp/current/llama-server --host 127.0.0.1 --port 8771 --models-dir ~/parley/models --models-max 1 \
  -ctk q8_0 -ctv q8_0 -fa on --cache-reuse 256 -np 1 --jinja --reasoning off --reasoning-budget 0 -c 8192 -ngl all
curl -s 127.0.0.1:8771/models          # every .gguf in models/; the brain loads one
```

Leave it running for now; step 8 makes it start at boot. llama.cpp warns that `cache_reuse is not supported by this context` for Gemma 4, as it does on Linux.

## 5. Colima

```sh
colima start --cpus 8 --memory 2 --disk 60 --mount "$HOME/parley:w"     # vz and virtiofs are the defaults
```

Colima keeps these in `~/.colima/default/colima.yaml`; a later `colima start` without options reads them. To change one, edit the file, then `colima stop && colima start`. Colima rewrites the file when it starts.

- **`cpu: 8`:** Whisper in the brain uses a thread per CPU, only while it decodes.
- **`memory: 2`:** only the brain runs there (0.7 to 0.9 GB with Whisper). Give it 5, with the swap below, if the voice service runs in Docker too.
- **`disk: 60`:** grows as used; the images take about 1 GB.
- **`mounts`:** only the repo, which every folder compose mounts is under.

Add 4 GB of swap in the VM, under `provision:` in that file. It is needed if XTTS runs in the VM (loading takes twice its weights, about 4 GB, for a moment), and a safety net otherwise:

```yaml
provision:
  - mode: system
    script: |
      [ -f /swapfile ] || { fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile; }
      swapon --show=NAME --noheadings | grep -qx /swapfile || swapon /swapfile
      sysctl -w vm.swappiness=10
```

Compose's services use the host network, which here is the VM's. Lima passes the VM's ports on to the Mac's 127.0.0.1 by itself, and the VM reaches the Mac's 127.0.0.1 as `host.lima.internal`:

```sh
docker run --rm --network host alpine wget -qO- -T 5 http://host.lima.internal:8771/health    # {"status":"ok"}
```

## 6. The brain, in Docker

Add these to `~/parley/.env`:

```sh
PARLEY_BREEZE=off                                   # explicit: Breeze on the Mac is a choice of its own (below)
PARLEY_DEVICE=cpu                                   # the CPU images, if the voice container is ever built
PARLEY_VOICE_UI_BIND=127.0.0.1
# llama.cpp and the voice service run on macOS; from the VM, host.lima.internal is the Mac's 127.0.0.1
PARLEY_LLM_URL=http://host.lima.internal:8771/v1
PARLEY_VOICE_URL=http://host.lima.internal:8765
# the containers run as you, so the files in data/ stay yours (id -u, id -g)
PARLEY_UID=501
PARLEY_GID=20
```

```sh
cd ~/parley
docker compose build brain
docker compose up -d --no-deps brain
curl -s 127.0.0.1:8770/api/info
```

**Always name the service:** a plain `docker compose up -d` would also start the `llm` and `voice` containers.

**The voice service in Docker instead** (slower, speed 1.39): leave `PARLEY_VOICE_URL` out, give the VM 5 GB with the swap, and run `docker compose build voice && docker compose up -d --no-deps brain voice`.

## 7. The voice service, on macOS

```sh
cd ~/parley
uv python install 3.11
uv venv --python 3.11 .venv-voice
uv pip install --python .venv-voice/bin/python torch torchaudio torchcodec
uv pip install --python .venv-voice/bin/python "coqui-tts==0.28.0" "transformers>=4.57,<5" six g2p-en segno imageio-ffmpeg av
.venv-voice/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"     # ... True
```

That gave torch 2.16.0, torchaudio 2.11.1, torchcodec 1.0.0, coqui-tts 0.28.0, transformers 4.57.6, av 18.1.1 and imageio-ffmpeg 0.8.2. The first lines are the voice Dockerfile's; two packages stand in for what the image gets from apt:

- **`imageio-ffmpeg`** brings the `ffmpeg` command, which reading recordings and changing the speed call:

  ```sh
  ln -sfn "$(.venv-voice/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv-voice/bin/ffmpeg
  ```

- **`av`** (PyAV) brings FFmpeg's libraries. torchcodec reads WAVs with them, and without them every `clone:` voice fails ("Could not load libtorchcodec"), while the built-in speakers work. PyAV names them with the full version (`libavutil.60.26.103.dylib`), and torchcodec asks for `libavutil.60.dylib`, so these links give them the short names too. Run it again after upgrading `av`:

  ```sh
  D=$HOME/parley/.venv-voice/ffmpeg-libs; SRC=$HOME/parley/.venv-voice/lib/python3.11/site-packages/av/.dylibs
  mkdir -p "$D"
  for f in "$SRC"/*.dylib; do
    b=$(basename "$f"); ln -sfn "$f" "$D/$b"
    short=$(echo "$b" | sed -E 's/^(lib[a-z0-9]+\.[0-9]+)\..*\.dylib$/\1.dylib/')
    [ "$short" != "$b" ] && ln -sfn "$f" "$D/$short"
  done
  ```

The service's settings, in `~/parley-launchd/voice-env.sh`. They are the compose `voice` service's, with this Mac's paths:

```sh
mkdir -p ~/parley-launchd ~/Library/Logs
cat > ~/parley-launchd/voice-env.sh <<'EOF'
# Parley's voice service on macOS (voice-native.sh reads this)
P=$HOME/parley
export PATH="$P/.venv-voice/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export VOICES_DIR=$P/voice/voices CACHE_DIR=$P/voice/cache CERTS_DIR=$P/voice/certs
export TTS_HOME=$P/voice/models HF_HOME=$P/voice/models/huggingface
export OVERRIDES_DIR=$P/data/overrides/voice
export COQUI_TOS_AGREED=1 PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export BIND_HOST=127.0.0.1 UI_BIND_HOST=127.0.0.1 KEEP_HOURS="${KEEP_HOURS:-4}" QUALITY="${QUALITY:-auto}" GPU_RESERVE_GB=0
export HOSTED_VOICES="${HOSTED_VOICES:-off}" BREEZE="${BREEZE:-off}"
export DYLD_LIBRARY_PATH=$P/.venv-voice/ffmpeg-libs
export NUMBA_CACHE_DIR=/tmp/parley-numba MPLCONFIGDIR=/tmp/parley-matplotlib
# the brain, in the VM, calls this service by that name (PARLEY_VOICE_URL); the Host check lets in IP addresses only
export ALLOWED_HOSTS=host.lima.internal
EOF
cat > ~/parley-launchd/voice-native.sh <<'EOF'
#!/bin/sh
# Parley's voice service on macOS. Arguments go to voice_server.py, e.g. --device mps, or --port 8785 --ui-port 0 to try it
cd "$HOME/parley/services/voice/server" || exit 1
. "$HOME/parley-launchd/voice-env.sh"
exec "$HOME/parley/.venv-voice/bin/python" voice_server.py "$@"
EOF
chmod +x ~/parley-launchd/voice-native.sh
~/parley-launchd/voice-native.sh --device mps
```

- **`--device mps`** (or `DEVICE=mps`) puts the speech models on the Apple GPU. The default, `auto`, takes CUDA when there is a card and the CPU otherwise, because only XTTS has been tried on MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1` runs what MPS can't do on the CPU.
- **The voice folder's parts** are `VOICES_DIR`, `CACHE_DIR` and `CERTS_DIR` here; a container has them next to the script.
- It loads XTTS in about 20 s. Then `curl -s 127.0.0.1:8765/voices` lists the voices.

## 8. Starting at boot (sudo)

LaunchDaemons, running as you with nobody logged in. LaunchAgents would wait for someone to log in on the Mac's screen, and an SSH login doesn't count. Metal and Colima's VM both work from a daemon. These files are made from your account's name and home:

```sh
~/parley/.venv-voice/bin/python - <<'EOF'
import grp, os, plistlib, pwd
home, user = os.path.expanduser("~"), pwd.getpwuid(os.getuid()).pw_name
env = {"HOME": home, "USER": user, "LOGNAME": user, "PATH": f"{home}/.local/bin:{home}/.local/lima/bin:/usr/bin:/bin:/usr/sbin:/sbin"}

def daemon(name, args, **more):
    log = f"{home}/Library/Logs/parley-{name}.log"
    job = {"Label": f"com.parley.{name}", "ProgramArguments": args, "UserName": user,
           "GroupName": grp.getgrgid(os.getgid()).gr_name, "EnvironmentVariables": env, "RunAtLoad": True,
           "KeepAlive": True, "ThrottleInterval": 10, "StandardOutPath": log, "StandardErrorPath": log, **more}
    with open(f"{home}/parley-launchd/com.parley.{name}.plist", "wb") as f:
        plistlib.dump(job, f)

daemon("llm", [f"{home}/llama.cpp/current/llama-server", "--host", "127.0.0.1", "--port", "8771",
               "--models-dir", f"{home}/parley/models", "--models-max", "1", "-ctk", "q8_0", "-ctv", "q8_0",
               "-fa", "on", "--cache-reuse", "256", "-np", "1", "--jinja", "--reasoning", "off",
               "--reasoning-budget", "0", "-c", "8192", "-ngl", "all"],
       WorkingDirectory=f"{home}/llama.cpp/current", ProcessType="Interactive")
# colima start returns once the VM runs: start it again only after a failed start, and let the VM outlive the job
daemon("colima", [f"{home}/.local/bin/colima", "start"],
       KeepAlive={"SuccessfulExit": False}, AbandonProcessGroup=True, ThrottleInterval=30)
daemon("voice", ["/bin/sh", f"{home}/parley-launchd/voice-native.sh", "--device", "mps"],
       WorkingDirectory=f"{home}/parley/services/voice/server", ProcessType="Interactive")
EOF
cat > ~/parley-launchd/install.sh <<'EOF'
#!/bin/sh
# Start Parley at boot (llama.cpp, Colima, the voice service). Run:  sudo sh ~/parley-launchd/install.sh
set -e
[ "$(id -u)" = 0 ] || { echo "Run it with sudo."; exit 1; }
cd "$(dirname "$0")"
for l in com.parley.llm com.parley.colima com.parley.voice; do
  plutil -lint "$l.plist" >/dev/null
  launchctl bootout "system/$l" 2>/dev/null || true
  install -o root -g wheel -m 644 "$l.plist" "/Library/LaunchDaemons/$l.plist"
  launchctl bootstrap system "/Library/LaunchDaemons/$l.plist"
done
sleep 5
for l in com.parley.llm com.parley.colima com.parley.voice; do
  echo "$l: $(launchctl print "system/$l" | grep -E '^\s*(state|pid|last exit code) =' | tr -s ' \t' ' ' | tr '\n' ';')"
done
EOF
```

Stop the llama.cpp and voice service you started by hand (Ctrl-C), then:

```sh
sudo sh ~/parley-launchd/install.sh
sudo pmset -a sleep 0 disksleep 0 autorestart 1     # don't sleep; start again after a power cut
```

Colima's job shows `not running` with `last exit code = 0`: that is `colima start` having finished. The brain container comes back by its compose restart policy. Reboot once, don't log in on the Mac's screen, and check from another machine over SSH (next step).

## 9. Checks

```sh
curl -s 127.0.0.1:8771/health                     # llama.cpp
curl -s 127.0.0.1:8765/voices | head -3           # the voice service
curl -s 127.0.0.1:8770/api/info                   # the brain: the model and the voice service reachable
lsof -nP -iTCP -sTCP:LISTEN | grep -E ':(8765|8766|8770|8771) '      # all on 127.0.0.1
cd ~/parley && docker run --rm --network host -v "$PWD/tools:/tools:ro" parley-brain python /tools/e2e_turns.py --audio
```

The logs are `~/Library/Logs/parley-{llm,colima,voice}.log` and `docker logs parley-brain-1`.

**After an update** (`git pull`): `docker compose build brain && docker compose up -d --no-deps brain`, and `sudo launchctl kickstart -k system/com.parley.voice` for the voice service.

## Trained voices

Train on a machine with an NVIDIA GPU, and let the Mac copy what you save there (README, Voice training):

1. On the machine that trains, set `PARLEY_VOICE_SHARE_KEY` to a long random key (in its `.env`, or on its Settings page), and restart its voice service. Its voice service has to be reachable from the Mac: on Kubernetes with `PARLEY_LAN=on`, port 8782 of its network address.
2. On the Mac, add the same key and that address to `~/parley-launchd/voice-env.sh`:

   ```sh
   export SHARE_KEY='the same key' FOLLOW_URL=http://192.168.1.20:8782
   ```

3. **Let the voice service reach that machine.** macOS 15's Local Network privacy blocks a LaunchDaemon that runs as a user from addresses on the local network, while the same command works over SSH; the log then says `can't connect (EHOSTUNREACH)`. Allow that one address (macOS 15.5 or newer; `AllowedEthernetLocalNetworkAddresses` if the Mac reaches it by cable, `route -n get <address>` names the interface), then restart the Mac:

   ```sh
   sudo defaults write com.apple.network.local-network AllowedWiFiLocalNetworkAddresses -array "192.168.1.20/32"
   sudo shutdown -r now
   ```

4. After a change to `voice-env.sh` alone, `sudo launchctl kickstart -k system/com.parley.voice`. The log says `Copying trained voices from …`, and then `[follow] copied '<name>'` for each voice saved there (about 1.8 GB each) and `[follow] copied <name>.wav` for its recording, which `clone:` and `breeze:` speak from. `curl -s 127.0.0.1:8765/api/info` shows `follow` with the time of the last look and any error.

Voices and recordings copied before, by hand or with rsync, are recognised by their sizes and not fetched again. A voice deleted on the machine that trains stays on the Mac, and so does a recording the Mac made itself under the same name. To copy them once by hand instead, from the machine that trains (the saved models and their recordings):

```sh
rsync -a -m --include='/*/' --include='/*/model/***' --exclude='*' <its voice folder>/voices/ you@mac:parley/voice/voices/
cd <its voice folder>/voices && for d in */model; do n=${d%/model}; [ -f "$n.wav" ] && rsync -a "$n.wav" you@mac:parley/voice/voices/; done
```

## From other devices

Parley answers on the Mac's 127.0.0.1 only. To open it to your home network at `http://<the Mac's address>/`, put Caddy in front: plain http on port 80, IPv4 only (IPv6 has no NAT in front of it), passing everything on to the brain, which passes the Voice Studio on at `/voice/`. Apps connect to `ws://<the Mac's address>/ws`.

- **There is no login.** Every device on your network can read and delete chats and characters, change voices and use the models, as with `PARLEY_LAN` in the cluster.
- **The Settings page stays on the Mac** (`http://127.0.0.1:8770/`): requests through Caddy carry `X-Forwarded-For`, and the brain refuses it to those without a token.
- **No microphone from other devices:** browsers allow it only on https pages and on the machine itself, so **Hold to talk** and recording voices work only on the Mac.
- **Web pages on other sites are refused,** unless `PARLEY_ALLOWED_ORIGINS` in `.env` names the site. After a change there: `docker compose up -d --no-deps brain`.
- **Caddy runs as root.** macOS's Local Network privacy stopped a LaunchDaemon running as a user from reaching the network (Trained voices, above), and Apple exempts programs running as root. Its binary and its files belong to root, so the account that runs Parley can't change what root runs.

Download Caddy (with `dl` from step 1) and put it in place:

```sh
cd ~/.local/src
dl caddy.tgz https://github.com/caddyserver/caddy/releases/download/v2.11.9/caddy_2.11.9_mac_arm64.tar.gz d075afc620376679a77b453399bf7ada264cab3280b2833e4ed1372abc0c1c13
tar -xzf caddy.tgz caddy
sudo install -d -o root -g wheel -m 755 /usr/local/libexec/parley /usr/local/etc/parley
sudo install -o root -g wheel -m 755 caddy /usr/local/libexec/parley/caddy
```

`/usr/local/etc/parley/Caddyfile`, owned by root:

```
{
	admin off
	auto_https off
	persist_config off
}

http://:80 {
	bind tcp4/0.0.0.0
	reverse_proxy 127.0.0.1:8770
}
```

`/Library/LaunchDaemons/com.parley.http.plist`, owned by root (no `UserName`, so it runs as root):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>com.parley.http</string>
	<key>ProgramArguments</key>
	<array>
		<string>/usr/local/libexec/parley/caddy</string>
		<string>run</string>
		<string>--config</string>
		<string>/usr/local/etc/parley/Caddyfile</string>
		<string>--adapter</string>
		<string>caddyfile</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>HOME</key>
		<string>/var/root</string>
	</dict>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>StandardOutPath</key>
	<string>/Library/Logs/parley-http.log</string>
	<key>StandardErrorPath</key>
	<string>/Library/Logs/parley-http.log</string>
</dict>
</plist>
```

```sh
sudo /usr/local/libexec/parley/caddy validate --config /usr/local/etc/parley/Caddyfile --adapter caddyfile
sudo launchctl bootstrap system /Library/LaunchDaemons/com.parley.http.plist
```

Then `http://<the Mac's address>/` opens the studio from another device; `ipconfig getifaddr en0` (cable) or `en1` (Wi-Fi) gives the address. Give the Mac a fixed address in your router, so it stays the same.

## Breeze on the Mac

Breeze runs on audio.cpp, which has a Metal build for macOS. It works there, but on 16 GB not beside a 12B chat model: Metal lets the GPU have about 10.7 GB of the 16, Gemma takes 8.7 GB of it and Breeze 4.1 GB, so its first line fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. With the chat model unloaded it takes 1.2 s for each second of speech on the base M4, so there would be pauses between sentences; it is bound by memory bandwidth, and a Pro or Max chip has more. Breeze's takes differ from the same seed on CUDA (audio.cpp makes its random numbers differently off CUDA); the words are the same.

**With a smaller chat model it fits** (checked 2026-12-17 on the 16 GB M4): Gemma 4 E4B (Q4_K_M, 5.3 GB file) and Breeze, with nothing out of memory.
- E4B replies at 21 to 28 tokens a second (Gemma 12B: 12.8). Its replies are a smaller model's, so judge them as well as the voice.
- Time to first audio (`tools/e2e_turns.py --audio`, a character with a `breeze:` voice): 5.3, 8.3 and 6.5 s over 3 replies, median 6.5 s (5.2 s with Gemma 12B and XTTS). One reply of 7.7 s had about 2 s of pauses; the others had none.
- Swap grew to about 2 GB of 3, with 47% of memory free.
- Quality `auto` is `low` there, one speech model at a time: a `breeze:` voice unloads XTTS, and the next XTTS or `trained:` voice loads it again. Keep the characters you talk to on one kind.

The E4B file, from the same publisher as the 12B, at a pinned revision:

```sh
cd ~/parley
curl -fL -C - -o models/gemma-4-E4B-it-Q4_K_M.gguf.part \
  https://huggingface.co/lmstudio-community/gemma-4-E4B-it-GGUF/resolve/99210a71094c6aa8559f764e0cadedd7d89de94d/gemma-4-E4B-it-Q4_K_M.gguf
echo "0ffb122c8b6921f13cbc34186e052524d0b5803b17f4867b7197a561400b3770  models/gemma-4-E4B-it-Q4_K_M.gguf.part" | shasum -a 256 -c \
  && mv models/gemma-4-E4B-it-Q4_K_M.gguf.part models/gemma-4-E4B-it-Q4_K_M.gguf
sudo launchctl kickstart -k system/com.parley.llm   # llama.cpp lists models/ only when it starts
```

Then pick it in the studio's model dropdown.

Breeze itself, on a Mac with more memory or beside a smaller chat model:

```sh
cd ~/.local/src
dl audiocpp.tgz https://github.com/0xShug0/audio.cpp/releases/download/v0.9.8/audio-v0.9.8-lib-macos-arm64-metal.tar.gz a01fd1d8a2268745490b6750bc3f15947ae8ded562c002fb47fc7a53e3771111
mkdir -p audiocpp ~/.local/lib/audiocpp && tar -xzf audiocpp.tgz -C audiocpp
cp -a audiocpp/libs/. audiocpp/LICENSE ~/.local/lib/audiocpp/
```

Then add `export AUDIOCPP_LIB=$HOME/.local/lib/audiocpp/libaudiocpp.dylib` to `voice-env.sh`, and turn on **Breeze voices** on the Settings page, on the Mac itself (or set `BREEZE=on` in `voice-env.sh` and restart the voice service). It downloads its weights (5 GB) the first time, or copy `voice/models/breeze/` from another Parley machine. Breeze copies the clips in `voice/voices/`, and voices copied from a machine that trains bring theirs (Trained voices, above).

- **Its references** are written down by Whisper on the CPU. With under 8 GB available it picks `openai/whisper-small`; `STUDIO_ASR_MODEL=openai/whisper-large-v3-turbo` takes the better one, if it is in the Hugging Face cache (it takes about 4 GB for a moment).
- **Its check before starting** asks for 4.7 GB of free memory, which on a Mac is what macOS can give without swapping (`vm_stat`). It says nothing about Metal's own limit.
- Raising that limit (`sudo sysctl iogpu.wired_limit_mb=…`) is untried.
