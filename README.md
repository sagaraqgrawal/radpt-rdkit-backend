# RADPT RDKit Backend — Deployment Guide

This is a small Python API that computes **real** molecular descriptors with RDKit
(molecular weight, LogP, TPSA, QED, Lipinski/Veber/Egan/Ghose/Muegge filters,
PAINS/Brenk structural alerts, and more). RADPT calls it so those numbers are
genuinely *calculated from structure*, not AI-estimated.

It runs separately from your Cloudflare AI Worker. The AI Worker still handles the
ADMET/tox predictions RDKit cannot compute (hERG, DILI, CYP, clearance, etc.).

--------------------------------------------------------------------------------
## Files in this folder
- `app.py`            — the Flask + RDKit API
- `ad.py`             — applicability-domain assessment (imported by app.py)
- `sar.py`            — MCS series alignment + R-group extraction (imported by app.py)
- `requirements.txt`  — Python dependencies
- `render.yaml`       — Render blueprint (optional one-click config)
- `README.md`         — this guide

**All of `app.py`, `ad.py` and `sar.py` must be uploaded together.** They are plain
imports with no extra dependencies, but if `sar.py` is missing the `/sar` endpoint
returns HTTP 503 and the SAR view in RADPT falls back to unaligned structures. The
health check at `/` reports which modules actually loaded, so check there first if
something looks missing.

--------------------------------------------------------------------------------
## Deploy on Render.com (free, ~5 minutes)

### Option A — via GitHub (recommended)
1. Create a free GitHub account if you don't have one.
2. Make a new repository, e.g. `radpt-rdkit-backend`.
3. Upload these files to it: `app.py`, `ad.py`, `sar.py`, `requirements.txt`, `render.yaml`.
4. Go to https://render.com → sign up (free) → **New +** → **Web Service**.
5. Connect your GitHub and pick the `radpt-rdkit-backend` repo.
6. Render auto-detects Python. Confirm these settings (render.yaml sets them too):
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120`
   - **Instance type:** Free
7. Click **Create Web Service**. First build takes ~3-5 min (RDKit is a big wheel).
8. When it's live you'll get a URL like:
   `https://radpt-rdkit.onrender.com`
9. Test it in your browser — visiting that URL should show a JSON block starting
   `{"status":"ok","service":"RADPT RDKit backend v4", ...}` with a `components`
   object. Check that `components.sar.available` is `true` and
   `components.applicability_domain.available` is `true`.

### Option B — without GitHub
Render also supports deploying from a public Git URL or via their CLI; GitHub is
simplest. If you prefer, zip these files and use Render's "Deploy from Git" flow.

--------------------------------------------------------------------------------
## Connect it to RADPT
1. Copy your live Render URL (e.g. `https://radpt-rdkit.onrender.com`).
2. Open `radpt.html`, find the line near the top of the main script:
       const RDKIT_URL = "https://YOUR-RDKIT-SERVICE.onrender.com";
   Replace it with your real URL. **No trailing slash.**
3. Re-upload `radpt.html` to radgent.com. Done.

--------------------------------------------------------------------------------
## Endpoints
| Method | Path           | Purpose |
|--------|----------------|---------|
| GET    | `/`            | health check + which components loaded |
| POST   | `/descriptors` | descriptors, rule filters, alerts, AD for one SMILES |
| POST   | `/batch`       | the same for up to 200 compounds |
| POST   | `/sar`         | align an analogue series on its common core (see below) |

### POST /sar
```json
{ "compounds": [ {"name": "Propranolol", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12"},
                 {"name": "Atenolol",    "smiles": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"} ],
  "reference_index": 0, "mcs_timeout": 10, "width": 300, "height": 240 }
```
Returns the maximum common substructure, an SVG per compound drawn in the same
orientation with the atoms outside the core highlighted, and the differing
fragments as R-groups with attachment points.

Two things in the response matter more than the rest:
- `mcs.completed` — `false` means FindMCS hit its timeout, so you have the best
  substructure found in that time, **not** the proven maximum. Do not describe a
  timed-out result as "the" common scaffold.
- `mcs.coverage_mean` — the fraction of each structure sitting inside the core.
  Below 0.5 the compounds are not a substitution series and the reported R-groups
  are arbitrary slices; `mcs.low_coverage_warning` says so explicitly.

Caps: 60 compounds per request, `mcs_timeout` clamped to 1–30 s. The timeout cap
matters on the free tier — FindMCS holds its worker for the whole duration, and a
single-worker dyno serves nothing else while it runs.

## Important note about Render's free tier
Free services **sleep after ~15 minutes of inactivity** and take ~30-50 seconds to
wake on the next request. So the first RDKit call after idle time will be slow; RADPT
handles this gracefully (it shows a "waking calculation engine…" state and falls back
to AI values if the backend is still asleep). If you want it always-on, Render's
paid tier removes the sleep, or you can ping the health URL every few minutes with a
free uptime service like UptimeRobot.

--------------------------------------------------------------------------------
## Security (optional but recommended)
In `app.py`, the CORS line currently allows any origin (`"*"`). Once it works, lock it
to your site:
    CORS(app, resources={r"/*": {"origins": "https://radgent.com"}})
Then redeploy.
