# Deploying ClinSearch

ClinSearch ships as a single Docker image. The recommended free host is a
**Hugging Face Docker Space** (16 GB RAM, 2 vCPU), which comfortably fits the MedCPT
query encoder and cross-encoder that every search needs (about 1.5 GB of RAM).
Render's free and Starter plans (512 MB) are too small for the models.

## The Docker image

- Python 3.14 (the codebase uses 3.14-only syntax; a 3.13 image fails at import).
- CPU-only PyTorch, so no CUDA libraries are pulled in.
- The pinned MedCPT query encoder and cross-encoder are downloaded at build time, so the
  first search doesn't stall on a download.
- On start, the entrypoint seeds the bundled 25-article demo corpus and index (no network).
- Default answer mode is the fast offline extractive mode. Real mode uses Gemini when
  `GEMINI_API_KEY` is set, otherwise local Qwen2.5-1.5B (loaded in the background at
  startup; roughly a minute or more per answer on a CPU host).

Build arguments:

| Arg | Default | Effect |
| --- | --- | --- |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cpu` | Wheel index for torch |
| `PRELOAD_MODELS` | `1` | Bake the MedCPT models into the image |
| `PRELOAD_GENERATOR` | `0` | Also bake Qwen2.5-1.5B (~3 GB) for real mode |

Run it locally:

```bash
docker build -t clinsearch .
docker run --rm -p 8000:8000 clinsearch
# open http://localhost:8000
```

## Hugging Face Space (automatic deploys from `main`)

1. Create a Hugging Face account and an **access token with write permission**
   (huggingface.co → Settings → Access Tokens).
2. In this GitHub repository go to **Settings → Secrets and variables → Actions** and add:
   - secret `HF_TOKEN`: the token from step 1
   - variable `HF_SPACE`: the Space id, e.g. `your-username/clinsearch`
3. Push to `main`, or run the **Deploy to Hugging Face Space** workflow by hand.
   The workflow creates the Space if it doesn't exist and uploads the app. The Space
   then builds the Dockerfile (about 10 minutes the first time).

Optional, for fast real-mode answers: add a `GEMINI_API_KEY` repository secret (from
aistudio.google.com). The deploy workflow copies it into the Space's secrets, and real mode
then answers with Gemini in a few seconds instead of running Qwen on the CPU. Questions and
retrieved abstracts are sent to Google's API when this is enabled.

The app is then live at `https://huggingface.co/spaces/<your-username>/clinsearch`.

## Verifying real-model behaviour

`scripts/e2e_smoke.py` runs every dashboard setting (search and ask at each `top_k`, offline
and real mode) against the real models and prints a pass/fail table. It runs in the
**E2E (real models)** GitHub workflow on pull requests that touch application code, and can be
run locally with network access:

```bash
uv run python scripts/e2e_smoke.py            # full run, including Qwen
uv run python scripts/e2e_smoke.py --skip-real
```

## Google Cloud Run (alternative to Hugging Face)

The `Deploy to Google Cloud Run` workflow builds the same Dockerfile with Cloud Build and
serves it on Cloud Run (4 GiB RAM, 2 CPUs, scales to zero when idle; the first request after
idling takes a minute while the models load).

One-time setup:

1. Create a Google Cloud project with billing enabled (the free tier covers light use).
2. Enable the APIs: Cloud Run, Cloud Build, Artifact Registry.
3. Create a service account with roles `Cloud Run Admin`, `Cloud Build Editor`,
   `Service Account User`, `Storage Admin` and `Artifact Registry Writer`, and create a JSON key.
4. In the GitHub repository settings add secret `GCP_SA_KEY` (the JSON), variable
   `GCP_PROJECT_ID`, and optionally variable `GCP_REGION` and secret `GEMINI_API_KEY`.
5. Run the workflow from the Actions tab. The service URL is printed at the end of the run.
