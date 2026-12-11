# Integración con el supervisor del host (opcional)

ML Lab funciona solo. Si en la misma máquina hay un supervisor (por ejemplo el de `local-llm-node`, que administra
Ollama y el modo juego), se coordinan por archivos en la carpeta de estado del supervisor. Se activa con
`MLLAB_SUPERVISOR_STATUS=<ruta a status.json>`.

| Archivo | Quién lo escribe | Significado |
|---|---|---|
| `status.json` | supervisor | `state` (`running`, `paused-game`, `paused-manual`, `paused-lab`…), `owner_active` y `owner_reason` (el dueño está usando la PC) |
| `lab-gpu.on` | ML Lab | Un trabajo del admin necesita la VRAM: el supervisor detiene Ollama. Se reescribe cada 10 s; el supervisor lo ignora si tiene más de 60 s, así que un laboratorio caído nunca deja Ollama apagado |
| `lab-unavailable.on` | el dueño (atajo o panel Admin de ML Lab) | Los invitados no pueden entrenar |

Reglas:

- Con `paused-game`/`paused-manual`, los trabajos en GPU de todos se pausan (con checkpoint) y siguen al volver.
- Con `owner_active` o `lab-unavailable.on`, o si el admin tiene un trabajo en marcha, los invitados reciben HTTP 423
  y sus trabajos en curso se pausan hasta que la PC queda libre.
- Solo los trabajos del admin pueden pedir `lab-gpu.on`. Si la VRAM libre no alcanza para el trabajo de un invitado,
  se rechaza con un mensaje claro.

Sin supervisor, el interruptor "No disponible" del panel Admin guarda `lab-unavailable.on` en la carpeta de datos.
