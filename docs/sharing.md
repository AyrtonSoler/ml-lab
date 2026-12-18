# Sharing ML Lab with people you trust

The goal: guests use the lab from their browser without being able to reach anything else on your PC, and nothing is
opened to the internet. Two separate layers do this.

1. **Network (Tailscale).** A guest can only reach port 443 on that machine, which is Tailscale Serve with HTTPS.
2. **Application (ML Lab).** A guest needs an account, created from a single-use invitation. They see only their own
   work, and they cannot train while you are using the PC.

None of these steps run on their own. Do them when you decide to share.

## 1. Publish the lab inside your tailnet (Tailscale Serve)

ML Lab keeps listening on `127.0.0.1:8700` only. Serve publishes it over HTTPS at
`https://<machine>.<tailnet>.ts.net` with an automatic certificate. Do not use **Funnel**, which would open it to the
internet.

The first time, `tailscale serve` asks you to enable HTTPS for the tailnet with a link. On that page, **uncheck
Funnel**: it comes checked and would open services to the internet. Enabling HTTPS writes the machine's name
(`<machine>.<tailnet>.ts.net`) to the public certificate transparency logs; the name says nothing about you and only
works inside the tailnet.

On the PC, in a terminal:

```powershell
tailscale serve --bg --https=443 http://127.0.0.1:8700
tailscale serve status      # check it
# to remove it: tailscale serve --https=443 off
```

In `C:\mllab\app\backend\.env`:

```ini
MLLAB_COOKIE_SECURE=true          # the cookie only travels over HTTPS
MLLAB_TRUST_PROXY_HEADERS=true    # Serve runs on the same machine: use its X-Forwarded-For to rate-limit sign-ins
# If the browser gets "cross-origin request refused", add the exact Serve URL:
# MLLAB_ALLOWED_ORIGINS=["https://<machine>.<tailnet>.ts.net"]
```

Restart the task (`Restart-ScheduledTask MLLab`, or sign out and back in) and open the Serve URL from the Mac.

## 2. Limit guests to port 443 (tailnet policy)

Before sharing, go to **Admin console → Access controls** and add the grant from
[`tailscale-policy.example.hujson`](tailscale-policy.example.hujson) to your policy:

```json
{"src": ["autogroup:shared"], "dst": ["mllab-pc"], "ip": ["tcp:443"]}
```

where `mllab-pc` is the lab's machine, declared in `hosts` with its Tailscale IP (see the example file). Name the
machine rather than `"*"`: with `"*"`, any machine you share later, for whatever reason, would also open 443 to these
guests. `autogroup:shared` is the devices of people who accepted a share. With this grant they only reach port 443 of
the machine you name. Keep the `tests` section (with a real guest) so the console checks that SSH, Ollama, file sharing
and the lab's own port stay denied.

**Do this before step 3.** The default policy lets everyone reach every port, and the Windows firewall does not help
here: Tailscale adds a rule (`Tailscale-In`) that accepts all traffic on its interface. Without the grant, a guest
would reach file sharing, SSH and Ollama, which has no password.

## 3. Harden the PC (Windows)

Two scripts, from an administrator terminal on the PC:

```powershell
# A second barrier: tailnet devices that are not yours reach TCP 443 only, whatever the tailnet policy says.
# Re-run it after adding a device of your own to the tailnet.
powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\tailnet-guard.ps1

# Run the lab under its own account without administrator rights (see the script header for every step).
powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\service-account.ps1
```

If a supervisor from another project shares the PC (game mode, presence), make sure no ordinary account can write
the scripts it runs. `service-account.ps1` warns when that folder is open to everyone.

## 4. Share the machine

**Admin console → Machines → (the PC) → Share…**, then invite by email or copy the link. The guest needs their own
Tailscale account, which is free. A shared machine is quarantined: it cannot start connections to your devices.

## 5. Create their ML Lab account

In the lab, open **Admin → Invite someone**. Write a note saying who it is for, choose when it expires and copy the
link. It works **once**, it is shown only once, and the code travels in the `#invite=…` fragment, which the browser
sends neither to the server nor in the Referer header. Send it through a private channel.

Create the invitation from the Serve address (`https://<machine>.<tailnet>.ts.net`), not from an SSH tunnel: the link
uses the address you are browsing.

When the guest opens it, they choose a username and a password of at least 10 characters, and they are in.

## What a guest can and cannot do

| Can | Cannot |
|---|---|
| Upload datasets (up to 100 MB each, 1 GB in total) | Download datasets from the internet (MNIST, CIFAR and so on: the admin does that) |
| Train on the GPU, one job at a time, up to 60 minutes each | Stop Ollama to free GPU memory (they get a message if the job does not fit) |
| View, compare, export and delete **their own** runs (up to 300, using up to 10 GB) | See other people's runs, datasets or activity |
| Use the playground | Train while you use the PC, a game is running, you have a job running, or guest training is blocked |

Guests also cannot upload or train when the disk has less than 20 GB free. Change the quotas in `.env`
(`MLLAB_MAX_JOBS_PER_USER`, `MLLAB_GUEST_JOB_MINUTES`, `MLLAB_GUEST_MAX_RUNS`, `MLLAB_GUEST_RUNS_MB`,
`MLLAB_MAX_UPLOAD_MB_USER`, `MLLAB_STORAGE_MB_USER`, `MLLAB_MIN_FREE_DISK_GB`).

## While it is shared

- **Admin → Guest training:** the block switch stops guests from training even when you are away from the PC.
- **Admin → Users:** Disable signs the person out and stops their jobs at once. Sign out everywhere makes them sign in
  again.
- **Admin → Activity:** sign-ins, failed attempts, jobs started, exports and deletions.
- To stop sharing, remove the share in the Tailscale console (this cuts the network) and disable the account.
