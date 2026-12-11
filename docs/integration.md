# Integration with a host supervisor (optional)

ML Lab works on its own. If the same machine runs a supervisor (for example the one in `local-llm-node`, which
manages Ollama and game mode), the two coordinate through files in the supervisor's status folder. Turn it on with
`MLLAB_SUPERVISOR_STATUS=<path to status.json>`.

| File | Written by | Meaning |
|---|---|---|
| `status.json` | supervisor | `state` (`running`, `paused-game`, `paused-manual`, `paused-lab`…), plus `owner_active` and `owner_reason` (the owner is using the PC) |
| `lab-gpu.on` | ML Lab | An admin job needs the GPU memory, so the supervisor stops Ollama. It is rewritten every 10 s and the supervisor ignores it once it is older than 60 s, so a crashed lab never leaves Ollama off |
| `lab-unavailable.on` | the owner (a shortcut or ML Lab's Admin page) | Guests cannot train |

Rules:

- With `paused-game` or `paused-manual`, everyone's GPU jobs pause (with a checkpoint) and resume afterwards.
- With `owner_active`, `lab-unavailable.on`, or an admin job running, guests get HTTP 423 and their running jobs pause
  until the PC is free.
- Only admin jobs can request `lab-gpu.on`. If there is not enough free GPU memory for a guest's job, it is refused
  with a clear message.

Without a supervisor, the block switch on the Admin page stores `lab-unavailable.on` in the data folder.
