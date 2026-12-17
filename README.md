# ML Lab

A visual lab for building, training and evaluating machine learning models while **watching them learn**: loss
curves, decision boundaries, weights, gradients and activations, updated as training runs.

The same code runs on a PC with an NVIDIA GPU (CUDA), on an Apple Silicon Mac (MPS) or on the CPU. The interface is a
web page, and all drawing happens in the browser, so the GPU only trains.

```
Browser ──HTTP/WebSocket──▶ API (FastAPI) ──▶ one process per training job (PyTorch, CUDA/MPS/CPU)
  React UI + canvas           sessions, queues,     rate-limited telemetry,
                              availability          summaries computed on the GPU
```

## What is in it

- **Learn.** Topics that explain one idea each, with equations and figures you can change.
- **Playground.** A 2D network you can watch fit a dataset you draw, agents that learn to play small games, a digit
  classifier you draw for, a navigable latent space and several models' decision boundaries side by side.
- **Experiment.** Classic ML (linear and logistic regression by gradient descent, KNN, trees, random forests,
  boosting, SVM, naive Bayes, k-means, DBSCAN, PCA, t-SNE, UMAP), neural networks built layer by layer (dense,
  convolution, pooling, BatchNorm, dropout, residual blocks) and sequence models (RNN, LSTM, GRU and a small
  GPT-style transformer).
- **Data.** CSV, TSV, Parquet, NPZ and image ZIP uploads, built-in datasets (Iris, Wine, MNIST, CIFAR-10 and more),
  column profiles, scatter plots and correlations, and a 2D point editor.

Runs can be compared, continued from their weights, tuned with an Optuna search, exported to ONNX or torch.export
(.pt2), and printed as a one-page report.

**Export as code.** Any finished model (classic, network, sequence, autoencoder or agent) can be taken out of the
lab as a folder of plain Python: the model's code and weights, the data preparation it learned, a `predict.py` to
use it from your own project or the terminal, a `train.py` that trains it again with the same settings, a README and
the requirements. Export → Python code shows every file before you download the ZIP. Predicting with a classic model
needs only numpy (no pickle, no scikit-learn); networks need PyTorch. On the CPU, with the same data, `train.py`
gives the same weights as the lab: the bundle's code is the code the lab itself runs (`backend/mllab/bundle_runtime`).

## Status

| Phase | Contents | Status |
|---|---|---|
| F0 | Skeleton: API, authentication, process runner, live telemetry, Windows deployment | done |
| F1 | Datasets: uploads, built-ins, virtualized table, column profiles, 2D editor, leak-free preparation recipes | done |
| F2 | Classic ML with visible steps, confusion matrix, ROC/PR, residuals and feature importance | done |
| F3 | Network builder with shape and memory inference, live internals, checkpoints, comparison, Optuna, GPU priority over Ollama | done |
| F4 | Sequences: character language models, forecasting, row-by-row images; hidden states, gates, attention maps, embeddings | done |
| F5 | Playground: game-playing agents (DQN, PPO, neuroevolution), drawing and webcam with saliency and Grad-CAM, VAE latent space, boundaries | done |
| F6 | ONNX and .pt2 export, printable run reports, run deletion, templates per model type | done |
| F7 | Sharing: single-use invitations, admin panel, guest quotas, Tailscale Serve guide, security review | done |
| F8 | Interface and copy: navigation, Learn section, layout, light and dark themes, accessibility | done |
| F9 | Export as code: model, weights, preparation, predict.py and train.py for every kind of run, with a code viewer | done |

## Running it locally (Mac or Linux)

On macOS, XGBoost and LightGBM need the OpenMP runtime: `brew install libomp`.

```bash
cd backend
uv sync
uv run mllab create-admin <username>         # asks for the password
MLLAB_COOKIE_SECURE=false uv run mllab serve # http://127.0.0.1:8700
```

Frontend development with hot reload (proxies to the local API):

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173
```

## Windows PC with an NVIDIA GPU

From the Mac, with key-based SSH access to the PC:

```bash
scripts/mac/deploy.sh <ssh-host> 'C:\mllab\app' ['C:\path\to\status.json']
```

This builds the frontend, sends only the tracked files and runs `scripts/windows/install.ps1` on the PC, which sets up
the environment with uv, installs PyTorch with CUDA 13 and tests the GPU. Then, on the PC:

```powershell
cd C:\mllab\app\backend; uv run mllab create-admin <username>
# as administrator: start on boot (a scheduled task that stores no password)
powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\autostart.ps1
```

To use it from the Mac without opening any port, use an SSH tunnel:

```bash
ssh -N -L 8701:127.0.0.1:8700 <ssh-host>     # then open http://localhost:8701
```

## Security

The lab is meant to be shared with people you trust without putting the host machine at risk.

- **It listens on `127.0.0.1` only.** Remote access goes through an SSH tunnel or a TLS proxy (Tailscale Serve). The
  server never opens itself to the network.
- **Every route and the WebSocket require a session.** Passwords use argon2id. The session lives in an `HttpOnly`,
  `SameSite=Strict` cookie, every write carries a CSRF token, the Origin header is checked and sign-in attempts are
  rate-limited.
- **No user code runs.** Only jobs from a fixed catalog run, with parameters checked by a strict schema
  (`extra = forbid`, bounded ranges). Weights load with `torch.load(weights_only=True)`.
- **Uploads are data formats only:** CSV, TSV, Parquet, NPZ without pickle, and image ZIPs that are never extracted to
  disk. Size limits apply while the file arrives (413), each user has a storage quota, and files are converted to an
  internal format. Only the admin can start downloads from the internet (MNIST, CIFAR and so on).
- **Users are isolated.** Each person sees and controls only their own runs. The admin sees all of them.
- **The owner comes first.** While the owner is using the PC, a game is running or guest training is blocked, guests
  get "The lab is not available right now" (HTTP 423) and their running jobs pause until the PC is free.
- CSP, `X-Frame-Options` and `nosniff` headers; `gitleaks` in CI and pre-commit; no hostnames or personal data in the
  code (they go in `.env`, which is not tracked).
- **Invitation only:** the admin creates single-use links, and every guest has quotas and an activity log.

Details and the review: [docs/security.md](docs/security.md). Sharing over Tailscale: [docs/sharing.md](docs/sharing.md).

## Tests

```bash
cd backend && uv run pytest -q && uv run ruff check .
cd frontend && npm run build
```

## License

MIT
