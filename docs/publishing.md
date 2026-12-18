# Making the repository public (portfolio)

A checklist for the day you decide to publish it. None of this happens automatically.

## Before

- [ ] `gitleaks git --log-opts="--all"` finds nothing in the whole history (last check, December 2026: clean,
      also without the allowlist; see the last review in [security.md](security.md)).
- [ ] Search the tree and the history for personal data (hostnames, tailnet IPs, user paths, network names). Last
      check: clean. The only host example is generic (`my-gpu-pc`).
- [ ] **Commit emails:** the history shows two personal addresses: the one in your local git config (author of every
      commit you made) and your GitHub account's primary address (author of merges made on github.com). Both become
      public with the repository. To keep them private:
      1. GitHub → Settings → Emails: *Keep my email addresses private* and *Block command line pushes that expose my
         email*. Merges on github.com then use the `noreply` address.
      2. `git config user.email <id>+<user>@users.noreply.github.com` in this repository, for new commits.
      3. For the existing ones, rewrite them (`git filter-repo --mailmap`) **and publish the result as a new
         repository** (or delete and recreate this one): GitHub keeps pull request refs (`refs/pull/*/head`) pointing
         at the old commits, so a force-push alone leaves the old addresses reachable.
- [ ] Check that `.env` is not tracked (`git ls-files | grep -i env` should show only `.env.example`).
- [ ] License: MIT, with your name (already in `LICENSE`).
- [ ] `local-llm-node` is **not** published with this repo: it contains details of your network.

## README for the portfolio

- [ ] Screenshots or GIFs: the 2D network learning, the network builder live, attention maps, an agent playing,
      drawing with Grad-CAM, the latent space, a Learn topic.
- [ ] Architecture section (done) and a link to [security.md](security.md).
- [ ] A link to the static demo, if it gets published (see below).

## A public demo without your PC

Planned for after the interface phase. A static build of the frontend on GitHub Pages with a demo mode that replays
recorded runs (saved metrics and views) and runs in the browser the parts that need no server (2D boundaries, Learn
topics, digits with a model exported to ONNX). That way nobody outside ever reaches your GPU.

## When publishing

1. GitHub → Settings → General → Change visibility → Public.
2. Turn on *Secret scanning* and *Push protection* (Settings → Code security).
3. Check that CI (`ci.yml`: gitleaks, ruff, pytest and the build) passes.
