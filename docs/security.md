# Security

ML Lab runs on a personal machine and is meant to be shared with a few trusted people. This document covers the
threat model, the controls and the latest review.

## Threat model

| Who | What they must not be able to do |
|---|---|
| Anyone on the internet | Reach the lab at all |
| A tailnet device without an account | Use the API or the WebSocket, or see any data |
| A guest | Run their own code, read files on the host, see other people's work, reach SSH or Ollama, use the GPU while the owner is using it, or exhaust disk or GPU indefinitely |
| A malicious page visited by a signed-in user | Act on their behalf (CSRF, cross-origin WebSocket, clickjacking) |

## Controls

**Network**
- The server listens on `127.0.0.1` only (the CLI warns if asked for another interface). Remote access goes through an
  SSH tunnel or Tailscale Serve over HTTPS. Never Funnel.
- Tailscale guests are limited to `tcp:443` by a grant for `autogroup:shared` ([sharing.md](sharing.md)). The
  Windows firewall is a second barrier.

**Identity**
- Accounts by invitation only: a random 192-bit code that works once and expires. Only its hash is stored, and the
  link carries it in the URL fragment, so it never reaches logs or the Referer header. Redeeming is atomic.
- Passwords use argon2id (10 characters minimum), with constant timing when the user does not exist.
- Sessions: a random token in an `HttpOnly`, `Secure`, `SameSite=Strict` cookie. The database stores only its
  SHA-256, and it expires after 12 hours. Changing the password or disabling the account ends all its sessions (the
  WebSocket re-checks the session on every client message and closes when the check fails).
- CSRF: a per-session token in `X-CSRF-Token` on every write, plus an `Origin` check, also on the WebSocket.
- Sign-in attempts are rate-limited per client and user (and, more loosely, per user overall). Invitation redemption
  is rate-limited per client.

**Authorization**
- Every route except `/api/health`, sign-in and redemption requires a session. Admin routes require the admin role.
- Runs and datasets are always looked up filtered by owner. "Does not exist" and "is not yours" both return 404, so
  ids are not revealed. The same applies to continuing from a run (`init_from`), export, generation, explanation and
  decoding.
- The WebSocket only delivers messages from runs the user can see.

**Execution**
- No user code runs: only jobs from a fixed catalog, with settings checked by strict schemas (`extra=forbid`, bounded
  ranges, patterned ids).
- Models are defined as a validated JSON graph, with shape inference, a parameter limit and a GPU memory estimate
  before training.
- Weights load with `torch.load(weights_only=True)`; no user pickles. NPZ files load with `allow_pickle=False`.
- Uploads: data formats only, size limited while the file arrives, image ZIPs read in memory (never extracted to
  disk) with limits on file count and uncompressed size, sanitized names, a per-user quota.
- Each job runs in its own process. Guests get one job at a time, a time limit per job (it stops and keeps what was
  trained) and a cap on saved runs.

**The owner comes first**
- While the owner uses the PC, a game is running, the owner has a job running or guest training is blocked, guests get
  HTTP 423 and their jobs pause. Only the admin can stop Ollama to free GPU memory or download datasets from the
  internet.

**Browser**
- Strict CSP (`script-src 'self'`, no inline), `frame-ancestors 'none'`, `X-Frame-Options: DENY`, `nosniff`,
  `Referrer-Policy: no-referrer`, and a `Permissions-Policy` that allows the camera only for the lab itself (for the
  drawing demo; the browser shrinks the image and sends only the version at the model's input size).
- HTML run reports escape every value and are served with a CSP that forbids scripts.

**Audit**
- Sign-ins, failed attempts and blocks, invitation redemptions, jobs started (with the device and whether they took
  the GPU), time limits, exports, deletions and admin actions are logged. See Admin → Activity.

**Repository**
- No hostnames, IPs, personal paths or secrets: everything machine-specific goes in `.env` (ignored), documented in
  `.env.example`. `gitleaks` runs in CI and before each commit.

## Review (F7)

Every route, the WebSocket, static file serving and the new flows (invitations, admin panel, export, reports,
deletion) were reviewed.

- Every route with data requires a session, and every access to a run or dataset goes through the owner check.
- Frontend serving resolves paths and checks that they stay inside the build folder.
- Deleting a run checks that its folder sits directly inside the runs folder and that the run is not active.
- **Fixed:** invitation redemption was rate-limited with a global key, so anyone with network access could block all
  redemptions. It is now per client. Codes are 192 bits, so guessing them is not feasible.
- Accepted risks: a guest can keep the CPU busy with short inference requests (serialized, with bounded sizes). The
  Tailscale identity header (`Tailscale-User-Login`) is not used for sign-in; the lab's own account is a second layer.
