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
- Tailscale guests are limited to `tcp:443` of the shared machine by a grant for `autogroup:shared`
  ([sharing.md](sharing.md)). That grant is the barrier for anything that arrives through Tailscale: on Windows,
  Tailscale adds a firewall rule (`Tailscale-In`) that accepts all inbound traffic on its interface, so the Windows
  firewall does not filter tailnet traffic. It still blocks the local network.
- Ollama has no authentication. Guests must never reach port 11434, and the policy tests check it.

**Identity**
- Accounts by invitation only: a random 192-bit code that works once and expires. Only its hash is stored, and the
  link carries it in the URL fragment, so it never reaches logs or the Referer header. Redeeming is atomic.
- Passwords use argon2id (10 characters minimum), with constant timing when the user does not exist.
- Sessions: a random token in an `HttpOnly`, `Secure`, `SameSite=Strict` cookie. The database stores only its
  SHA-256, and it expires after 12 hours. Changing the password or disabling the account ends all its sessions (the
  WebSocket re-checks the session on every client message and every 30 seconds, and closes when the check fails).
- CSRF: a per-session token in `X-CSRF-Token` on every write, plus an `Origin` check, also on the WebSocket.
- Sign-in attempts are rate-limited per client and user, and more loosely per user and per client overall, so a client
  cannot try name after name. Behind a proxy on the same machine the client address is the last `X-Forwarded-For`
  entry, the one the proxy wrote. Invitation redemption is rate-limited per client.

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
- Request bodies are capped (16 MB) before they are read, so no request can fill the server's memory. Uploads stream
  with their own limit.
- Uploads: data formats only, size limited while the file arrives, image ZIPs read in memory (never extracted to
  disk) with limits on file count and uncompressed size, sanitized names, a per-user quota. Parquet and NPZ headers
  are checked first: a small file that declares gigabytes once decompressed is refused before anything is allocated.
- The server runs under its own Windows account without administrator rights (`service-account.ps1`), so even a bug
  that let someone run code could not read the owner's files or change installed programs.
- Each job runs in its own process. Guests get one job at a time, a time limit per job (it stops and keeps what was
  trained) and a cap on saved runs, by count and by disk space. Guests cannot upload or train when the disk has less
  than 20 GB free.

**The owner comes first**
- While the owner uses the PC, a game is running, the owner has a job running or guest training is blocked, guests get
  HTTP 423 and their jobs pause. Only the admin can stop Ollama to free GPU memory or download datasets from the
  internet.

**Browser**
- Strict CSP (`script-src 'self'`, no inline, connections only to the lab itself), `frame-ancestors 'none'`, `X-Frame-Options: DENY`, `nosniff`,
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

## Review before sharing (December 2026)

The code and the host were checked again before opening the lab to guests.

**Fixed in the code**
- Request bodies had no size limit: a large enough request to the sign-in page could use up the server's memory.
- A client could try many usernames without being rate-limited, and each try costs an argon2 hash.
- The client address behind a proxy came from the first `X-Forwarded-For` entry, which the client can write.
- A small Parquet or NPZ upload could declare gigabytes of data and the server would try to allocate them.
- A guest could fill the disk with saved runs (300 runs of a large model). Runs now have a disk cap per guest and a
  floor of free disk space.
- A quiet WebSocket of a disabled account stayed open until the client sent something.

**Found on the host (Windows)**
- The tailnet policy allowed every port. The guest grant in
  [`tailscale-policy.example.hujson`](tailscale-policy.example.hujson) is required before sharing: without it a guest
  reaches file sharing (445), SSH and Ollama.
- The `Tailscale-In` firewall rule accepts everything on the Tailscale interface (see Network above).
  [`tailnet-guard.ps1`](../scripts/windows/tailnet-guard.ps1) adds block rules that win over it: devices that are not
  the owner's reach TCP 443 only.
- The lab ran under the owner's account, an administrator. [`service-account.ps1`](../scripts/windows/service-account.ps1)
  moves it to an account without administrator rights that can sign in only as a batch job, reads the app, writes only
  the lab's data, logs and cache, and is denied write access to folders any account could write (game launchers).
  Python and the environment live inside the lab folder as real copies, so the account needs nothing from anyone's
  profile.
- Folders created at the root of `C:` inherit "Authenticated Users: Modify". The lab folder no longer does, and a
  supervisor folder whose scripts run as the owner must not either.
- SSH accepts keys only. Remote Desktop and WinRM are off, SMBv1 is off, Defender and tamper protection are on.

## Review before making the repository public (December 2026)

The whole history (78 commits, every branch) and the code after F9 (export as code) were checked.

**History.** `gitleaks` with the default rules and without the repository's allowlist finds nothing. No binary file was
ever committed (no weights, datasets, databases, logs or screenshots). No user paths, real host names, tailnet names
or IPs: the only examples are placeholders (`my-gpu-pc`, `<machine>.<tailnet>.ts.net`, `100.x.y.z`) and test
addresses. `local-llm-node` appears only by name, as the optional host supervisor.

**Fixed in the code**
- *Code injection through an exported network.* The title of a generated `model.py` is a docstring that included the
  target column's name, which whoever uploads the CSV chooses. A guest could name a column so that it closed the
  docstring and added code, and an admin who exported that guest's run and ran `predict.py` would run it. Text from
  users is now reduced to one line of plain characters before it enters generated code (`codegen.safe_text`); every
  other value in generated code comes from validated schemas (numbers and fixed choices), and the rest of a bundle
  carries user text only as JSON or Markdown.
- *Guest exports and the free-disk floor.* Exporting as code writes a ZIP next to the run; guests now get the same
  507 as for uploads and jobs when the disk is below the floor. The ZIP counts toward their saved-runs cap.

**Fixed in the docs**
- [sharing.md](sharing.md) showed the guest grant with `"dst": ["*"]` while the example policy names the machine. With
  `"*"`, any machine shared later would also open 443 to guests; the doc now names the machine.

**What publishing the code changes.** The design was already meant to hold with the code known: no secrets in the
repository, every limit and check enforced by the server, and the network barrier (the tailnet policy and
`tailnet-guard.ps1`) lives in the Tailscale console and on the PC, not here. Someone who reads the code still needs to
be on your tailnet with a share, an account from a single-use invitation, and to get past the controls above.

