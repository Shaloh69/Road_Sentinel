# Deployment — hosting Road Sentinel on `irm-pc`

`irm-pc` is the deployment target: it runs the AI service, the Node service, the Next.js client, MySQL, and the Cloudflare tunnels. The Raspberry Pis connect back to it over Tailscale; the public reaches it over Cloudflare quick tunnels.

| Node | Tailscale IP | Role |
|---|---|---|
| `irm-pc` | `100.120.27.110` | **Host** — all services, MySQL, tunnels, trained models |
| `road-sentinel-pi4` | `100.98.53.95` | Camera A + LED matrix |
| `road-sentinel-pi5` | `100.94.18.9` | Camera B + LED matrix |
| `minniedumpor` | `100.111.57.42` | Development laptop |

## Why this split

- **Pi → server traffic uses Tailscale**, not the Cloudflare tunnel. Quick-tunnel URLs are regenerated on every restart, which would break the Pis' hardcoded service URLs each time. Tailscale IPs are stable.
- **Browser/public access uses the Cloudflare tunnel.** No port forwarding, no static IP, no domain needed.
- **MySQL is never exposed** — bound to `127.0.0.1` only, reachable neither through Tailscale nor the tunnel. The Node service talks to it over loopback on the same machine.

## `irm-pc` machine facts

Verified directly over SSH, not assumed:

| | |
|---|---|
| GPU | **NVIDIA RTX 3060 Ti, 8 GB** — the same GPU the vehicle model was trained on, so CUDA inference is available |
| Disks | **C: ~11 GB free** (nearly full — avoid installing anything large here), **D: ~292 GB free**, **E: ~465 GB free** |
| Repo location | `D:\RoadSentinel` — on D: deliberately, so `.data\`, `media\recordings\`, `node_modules\`, and the AI venv all land on the drive with space |
| Python | 3.14 is the default `python`, which **PyTorch and ultralytics do not support**. Use `py -3.12` — Python 3.12.10 is installed and is what the AI service venv is built from |
| Docker | **Not installed.** MySQL runs natively instead (see below) rather than via `docker-compose.yml`, because Docker Desktop plus its WSL2 image would not fit comfortably in C:'s remaining space |
| Node / Git / cloudflared | All installed and on PATH |
| Oracle downloads | `dev.mysql.com` returns **403 Forbidden** from this machine's IP (works fine elsewhere), so the MySQL ZIP has to be fetched on another machine and copied over |

## Prerequisites

- Node.js 18+ ✅
- Python 3.12 (via `py -3.12`) ✅
- Tailscale, connected as `100.120.27.110` ✅
- `cloudflared` ✅
- Git ✅
- MySQL — installed natively from the ZIP distribution, see below

## First-time setup

```bat
git clone https://github.com/Shaloh69/Road_Sentinel.git
cd Road_Sentinel
```

**Place the trained model weights.** `*.pt` files are gitignored, so they don't come with the clone. Copy the trained vehicle model to:

```
models\runs\vehicle\vehicle_yolo26n_day_20261130\weights\best.pt
```

That is the model in use since 2026-11-30: the original February model
fine-tuned on this road's night recordings, then its daytime ones
(docs/TRAINING.md 2b, 2c). The February model
(`vehicle_yolo26n_20260203_032528`) stays on irm-pc as the fallback; irm-pc's
previous `.env` is saved as `.env.bak-20261130`.

Then point `server\ai-service\.env` at it (an absolute path works too):

```env
TRAFFIC_MODEL_PATH=../../models/runs/vehicle/vehicle_yolo26n_day_20261130/weights/best.pt
DEVICE=cuda          # or cpu if this machine has no NVIDIA GPU
```

**Set the secrets** in `server\node-service\.env` (generate fresh ones — do not reuse the development laptop's):

```env
JWT_SECRET=<node -e "console.log(require('crypto').randomBytes(48).toString('hex'))">
ADMIN_PASSWORD=<a real password>
PI_AGENT_TOKEN=<a random shared secret — must match both Pis>
```

**Create the AI service venv:**

```bat
cd server\ai-service
python -m venv venv
venv\Scripts\pip install -r requirements.txt
cd ..\..
```

## MySQL on `irm-pc` (native, not Docker)

Docker isn't installed and C: is nearly full, so MySQL runs as a native Windows service from the ZIP distribution, with everything on D:

| | |
|---|---|
| Install root | `D:\RoadSentinel-mysql` |
| Data directory | `D:\RoadSentinel-mysql\data` |
| Config | `D:\RoadSentinel-mysql\my.ini` |
| Port | **3307** (matching the dev machine's Docker setup, so `.env` files are portable) |
| Bind address | **127.0.0.1 only** — never reachable over Tailscale or the tunnel |
| Windows service | `RoadSentinelMySQL` |
| Database / user | `roadsentinel` / `roadsentinel` |

Service control:

```bat
net start RoadSentinelMySQL
net stop RoadSentinelMySQL
```

Because `dev.mysql.com` returns 403 from this machine, the ZIP must be downloaded elsewhere and copied across (e.g. `scp mysql-winx64.zip "user@100.120.27.110:D:/"`).

> `docker-compose.yml` at the repo root is the **development-machine** path — MySQL 8.0 + Adminer in containers, data bind-mounted to `.\.data\mysql`. It is not used on `irm-pc`. Both setups deliberately use port 3307 and the same credentials so `.env` files work unchanged on either.

## Running

```bat
start.bat
```

Starts the AI service, Node service, and client, each in its own window, after scaffolding any missing `.env` files, installing absent Node dependencies, and warning about port conflicts.

> **On `irm-pc`, start MySQL first** (`net start RoadSentinelMySQL`) — `start.bat`'s Docker/compose steps are for the development machine and will report Docker as missing here. The three service launches still work.

Then, for public access:

```bat
tunnel.bat
```

Opens a Cloudflare quick tunnel for each of the three services and prints the assigned URLs.

## Wiring up the tunnel URLs

Quick-tunnel URLs are regenerated **every time cloudflared restarts** — including on reboot. After any tunnel restart, just run:

```bat
powershell -ExecutionPolicy Bypass -File rewire_tunnels.ps1
```

It reads the current URLs out of `.tunnels\*.log`, updates the client's `NEXT_PUBLIC_API_URL` and Node's `CORS_ORIGIN`, restarts both services, verifies the CORS header actually comes back, and prints your URLs.

### Two traps this script exists to avoid

**1. "Cannot reach the API" in the browser while `curl` returns 200.**
If Node's `CORS_ORIGIN` doesn't name the client's *current* tunnel origin, responses come back without an `Access-Control-Allow-Origin` header. `curl` doesn't care and shows a healthy `200`; a browser blocks the request entirely. So the API looks fine from the command line while the dashboard appears completely broken. To check for it directly:

```bat
curl -s -i -H "Origin: <client-url>" <node-url>/api/analytics/summary
```

If there's no `Access-Control-Allow-Origin` line in the response, that's the problem.

**3. The script used to pick the *oldest* tunnel URL.** (Fixed 2026-09-04.)

`cloudflared` **appends** to the same `.tunnels\*.log` file on every restart, so
a log accumulates every URL that tunnel has ever had. `Get-TunnelUrl` took
`Select-Object -First 1`, which is the oldest — a hostname from a tunnel that no
longer exists.

The failure is quiet and looks like success: both ports come up, the script
prints a full set of URLs, and the only hint is one line reading
`could not verify: The remote name could not be resolved` while the dashboard
is unreachable. It now takes `-Last 1`.

If you ever see the script report URLs that don't match the ones the tunnel
tasks just printed, that is this bug returning — check the logs have not been
hand-edited, or clear `.tunnels\*.log` before restarting the tunnels.

**2. `Stop-ScheduledTask` doesn't actually stop Node.**
The task launches `npm`, which spawns `nodemon`, which spawns `node`. Stopping the task leaves that child chain alive holding the **old** environment — so an edited `.env` silently has no effect and the symptom above persists through what looks like a restart. The node processes have to be killed explicitly:

```powershell
Get-Process node | Stop-Process -Force
```

> `AI_SERVICE_URL` deliberately stays on `http://localhost:8000`. Node and the AI service run on the same machine, so routing that hop out through Cloudflare and back would add latency for nothing. The AI tunnel exists only for external testing.

> If re-wiring after every restart gets tedious, a **named** Cloudflare tunnel with a real domain gives a fixed URL. Quick tunnels were chosen deliberately here (no account or domain needed), with this tradeoff accepted.

## Setting up the Raspberry Pis

Run on each Pi (they default to `irm-pc`'s Tailscale address, so no arguments needed):

```bash
PI_AGENT_TOKEN=<same token as node-service/.env> bash setup_pi4.sh   # on the Pi 4
PI_AGENT_TOKEN=<same token as node-service/.env> bash setup_pi5.sh   # on the Pi 5
```

Each installs three systemd services: `roadsentinel-camera`, `roadsentinel-display`, `roadsentinel-agent`.

To override the server address (e.g. to use a tunnel URL instead of Tailscale):

```bash
PI_AGENT_TOKEN=<token> bash setup_pi4.sh https://<node-url>.trycloudflare.com "" https://<ai-url>.trycloudflare.com
```

## Camera ingest (server-side, 15 fps)

Since 2026-11-28 the camera pipeline runs on `irm-pc`, not on the Pis.

```
camera --H.264 (640x480, 15 fps, ~38 KB/s)--> Pi camera_relay.py :8554
       --Tailscale--> irm-pc camera_sender.py --live-sync (RoadSentinel-Ingest task)
       --> AI on every frame --> boxes drawn on that frame --> Playout --> Node MJPEG
```

- **Why:** the Pis decoded the stream and uploaded JPEGs, which their hotspot
  uplinks carried at 1-2 fps. The camera's own H.264 substream is ~38 KB/s for
  15 fps. Measured on irm-pc (2026-11-28): Camera B 14.9 fps, frame gap p95
  77 ms; Camera A 14.5 fps (its relayed link stalls now and then).
- **Pi side:** `raspi_scripts/camera/camera_relay.py` (service
  `roadsentinel-relay`) forwards TCP 8554 to the camera's RTSP 554, accepting
  only Tailscale peers, and re-runs camera discovery when the camera's DHCP
  address changes. Installed as a systemd service on both Pis on 2026-11-30
  (`/etc/systemd/system/roadsentinel-relay.service`, script and a copy of
  `camera_sender.py` for discovery in `~/roadsentinel/relay/`, run with the
  `cam_venv` python, `Restart=always`). The old `roadsentinel-camera` sender
  is **disabled** on both: it posted every box with no `confirmed` rule, and
  running both double-posts. Verified: after a reboot both relays rediscovered
  their cameras' new DHCP addresses within 25 s, and the ingest read
  15.0 fps from each; every detection row posted after the switch had a speed
  (0 of 77 without one, against 96 of 188 from the old senders before it).
- **Server side:** `server/ingest/run_ingest.py` starts one sender per line of
  `server/ingest/cameras.env` (gitignored; `CAM-ID=rtsp://user:pass@<pi-tailscale-ip>:8554/...`)
  and restarts it if it exits. Logs: `server/ingest/logs/<camera>.log`; each
  sender logs `live: N fps shown, delay Xs` every 10 s.
- **Smoothness:** `Playout` releases frames by camera time (stream PTS) plus a
  delay sized to recent network jitter, 0.15-1.0 s.
- **Boxes** are drawn into the video on the frame they were detected in; the
  browser no longer overlays its own.
- **Frame rate** is the camera's own substream setting: the sender analyses
  every frame it delivers. Read or change it from the Pi
  with `raspi_scripts/camera/set_camera_fps.py --rtsp '<camera url>' [--set N]`
  (ONVIF; one login attempt, stops on an auth error). **Measured 2026-11-30:
  both cameras' substream (640x480 H.264) allows at most 15 fps** — it is
  already at its maximum. Only the main stream goes to 25 fps, and its
  smallest resolution is 1280x720 (currently H.265 at 2.5 Mbps), far more
  than the hotspot uplinks carry today (~0.3 Mbps per camera for the substream).
  The ingest's `--fps` only labels recordings, which are paced by wall clock.
- **Recording rollover** (every 5 min) closes the finished file in a
  background thread. Until 2026-11-30 it closed it inside the frame loop,
  which froze that camera's live view and detection for 17-26 s at every
  rollover on irm-pc. A gap of that size between two `live:` log lines right
  before `Recording segment started` means that regression is back.
  The finished file is then MOVED into the AI's `MEDIA_DIR` (`run_ingest.py`
  sets `RS_MEDIA_DIR` for the senders), not POSTed to `/api/storage/upload`:
  that endpoint reads the whole ~140 MB body and writes it on the AI's only
  event loop, and with both cameras rolling over together every detection
  stalled for ~2 min after each rollover. The Pis, which have no
  `RS_MEDIA_DIR`, still upload over HTTP.
- **Calibration changes** take effect when that camera's sender restarts:
  `schtasks /end /tn RoadSentinel-Ingest` then `/run` restarts both.

## Verifying

| Check | How |
|---|---|
| MySQL up | On `irm-pc`: `sc query RoadSentinelMySQL` shows `RUNNING` and port 3307 is listening. (Dev machine: `docker compose ps` — `roadsentinel-mysql` shows `healthy`) |
| Database contents | Dev machine only: Adminer at `http://localhost:8080` (server `mysql`, credentials per `docker-compose.yml`) |
| Cameras streaming | `curl <node-url>/api/public/status` — `cameras_online` should equal `cameras_total`. On a Pi, `tail ~/roadsentinel/logs/camera.log`: `sent=` must keep rising; a rising `dropped=` with a flat `sent=` means the camera works but the Pi's uplink to the server does not |
| AI service + model | `curl http://localhost:8000/api/stats` — `traffic_model.loaded` should be `true` after the first detection; the startup log must say `custom_model=True` (`False` means it silently fell back to the untrained stock model) |
| Node service | `curl http://localhost:3001/health`; startup log should show `Database: Connected` and `AI Service: Connected` |
| Client | `http://localhost:3000` |
| Public status page | `http://localhost:3000/status` |
| Pis online | Admin Terminal in the dashboard — both should show ONLINE |
| Vehicle counts | Counts are DISTINCT vehicles, not detection rows: each row carries the AI tracker's `vehicle_id` (`server/node-service/src/database/vehicles.ts`). A vehicle is only counted, boxed and posted once the AI has CONFIRMED it: seen in 3 frames, a speed measured, and its centre moved a quarter of its box's short side and at least 12 px, all within its first 4 s and never once it has been parked (`TrafficDetector.CONFIRM_FRAMES`). That keeps phantom boxes on roadside objects (which drift in place) out, and means every counted vehicle has a speed. A vehicle seen in only 1-2 frames is not counted. A parked car is never confirmed; one that crept in and then parked gets a `stationary=1` marker row and is left out of counts and the signs. A crossed calibration outline is ignored by the AI (logged once) and speed falls back to pixels-per-metre until it is redone. Restarting the AI service gives vehicles in view a new id, so expect at most one extra count per vehicle then |
| Speed calibration | After saving one in the Cameras page Calibration Tool, restart the ingest on irm-pc (`schtasks /end /tn RoadSentinel-Ingest`, then `/run`): the senders read `homography_points` only at startup |

**Camera A calibration, corrected 2026-11-30 (user-approved).** Its saved
outline was crossed: image points `[[253,193],[312,195],[146,298],[282,354]]`
for real points `[[0,0],[3.57,0],[3.57,10.3],[0,10.3]]` — the two near corners
clicked in swapped order. The AI rejects a crossed outline and fell back to
`pixels_per_meter` 8.6, which overstated distance near the camera 5-10x
(readings up to 119 km/h, 11 false speeding incidents in an hour, the sign stuck
on SLOW DOWN). Saved instead: `[[253,193],[312,195],[282,354],[146,298]]`, same
distances. Restore the old value only to undo this. Speed through a homography
is measured at the box's bottom-centre (where the vehicle meets the road), not
its centre.

## Known blockers

- **The services do not come back after a reboot.** (Found 2026-10-20.) The scheduled tasks are registered with `LogonType: Interactive` — "run only when user is logged on". The `AtStartup` trigger fires at boot, *before* anyone has logged on, so it is skipped — and logging on afterwards does not re-fire it. `irm-pc` rebooted at 18:59 on 2026-10-18, someone logged on at 19:00, and every service (AI, Node, client, tunnels) still stayed down for two days; only MySQL (a real Windows service) came back. (An earlier version of this note blamed nobody logging on — the `query user` output disproved that.)

  **Fix:** `install_services.ps1` now registers with `LogonType S4U` ("run whether the user is logged on or not", no stored password). Re-run it elevated on `irm-pc`, and switch the three `RoadSentinel-Tunnel-*` tasks the same way (Task Scheduler → task → *Run whether user is logged on or not*). As of 2026-10-20 the AI/Node/client tasks are S4U (verified with `Get-ScheduledTask`); the three tunnel tasks are still `Interactive`. Even with it applied, a reboot rotates the quick-tunnel URLs, so `rewire_tunnels.ps1` still has to run afterwards.

  Until then, after any reboot: start the three service tasks, bring the tunnels up, then run `rewire_tunnels.ps1`.

## Remote access

SSH works from the development laptop (key-based, no prompt):

| Host | Command |
|---|---|
| `irm-pc` | `ssh "malubay ivan ray@100.120.27.110"` — note the spaces in the username; the shell is `cmd`, so run PowerShell scripts as `powershell -NoProfile -ExecutionPolicy Bypass -File <script>` |
| Pi 4 | `ssh roadsentinel@100.98.53.95` (sudo needs a password) |
| Pi 5 | `ssh raspi5@100.94.18.9` (passwordless sudo; Tailscale SSH may ask for a one-time browser re-auth) |

## Disk space

MySQL data is a bind mount at `.\.data\mysql`. Recorded clips and snapshots go to `MEDIA_DIR`, which defaults to `server\ai-service\media\` inside the repo. Detections and recordings only grow, so check free space periodically.

**On `irm-pc`, clips live on E:** — `MEDIA_DIR=E:\RoadSentinel\media` is set in **both** `server\ai-service\.env` (it writes them) and `server\node-service\.env` (it serves them at `/media`). Both must agree, or new clips save to one place while the dashboard looks in another. Moved from D: on 2026-11-03 (15 files, 238 MB, count and size verified; old clips still play through the public URL). Clip URLs in the database are relative (`/media/recordings/...`), so moving the folder needs no database change — stop AI + Node, move, set both `.env`s, restart.

Uploads are spooled in `server\ai-service\.tmp\` (`UPLOAD_TMP_DIR`), not the Windows temp folder: `irm-pc`'s **C: is the owner's system drive and has been seen at 0 bytes free**, which coincided with every recording upload failing (HTTP 400) on 2026-11-03.
