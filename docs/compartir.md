# Compartir ML Lab con gente de confianza

Objetivo: que tus invitados usen el laboratorio desde su navegador **sin** poder tocar nada más de tu PC, y sin
abrir nada a internet. Hay dos capas independientes:

1. **Red (Tailscale):** el invitado solo llega al puerto 443 de esa máquina, que es Tailscale Serve con HTTPS.
2. **Aplicación (ML Lab):** necesita una cuenta, creada con una invitación de un solo uso; ve solo lo suyo y no entrena
   mientras tú usas la PC.

Ninguno de estos pasos se ejecuta automáticamente: hazlos tú cuando decidas compartir.

## 1. Publicar el laboratorio dentro de tu tailnet (Tailscale Serve)

ML Lab sigue escuchando solo en `127.0.0.1:8700`. Serve lo publica por HTTPS en `https://<maquina>.<tailnet>.ts.net`
con un certificado automático. No uses **Funnel**: eso lo abriría a internet.

En la PC, en una terminal:

```powershell
tailscale serve --bg --https=443 http://127.0.0.1:8700
tailscale serve status      # comprobar
# para quitarlo: tailscale serve --https=443 off
```

En `C:\mllab\app\backend\.env`:

```ini
MLLAB_COOKIE_SECURE=true          # la cookie solo viaja por HTTPS
MLLAB_TRUST_PROXY_HEADERS=true    # Serve está en la misma máquina: usar su X-Forwarded-For para limitar intentos
# Si el navegador recibe "cross-origin request refused", agrega la URL exacta de Serve:
# MLLAB_ALLOWED_ORIGINS=["https://<maquina>.<tailnet>.ts.net"]
```

Reinicia la tarea (`Restart-ScheduledTask MLLab` o reinicia la sesión) y abre la URL de Serve desde la Mac.

## 2. Limitar a los invitados al puerto 443 (política de la tailnet)

Antes de compartir, en **Admin console → Access controls**, agrega a tu política el grant de
[`tailscale-policy.example.hujson`](tailscale-policy.example.hujson):

```json
{"src": ["autogroup:shared"], "dst": ["*"], "ip": ["tcp:443"]}
```

`autogroup:shared` son los dispositivos de quienes aceptaron un "Share"; con ese grant solo llegan al 443 de lo que
compartiste. Incluye la sección `tests` (con un invitado real) para que la consola compruebe que 22, 11434 y 8700
quedan negados. El firewall de Windows sigue siendo una segunda barrera: las reglas de Ollama y del lab solo aceptan
la tailnet.

## 3. Compartir la máquina

**Admin console → Machines → (la PC) → Share…** e invita por correo, o copia el enlace. El invitado necesita su propia
cuenta de Tailscale (gratuita). Una máquina compartida está en cuarentena: no puede iniciar conexiones hacia tus
dispositivos.

## 4. Crear su cuenta en ML Lab

En el laboratorio, pestaña **Admin → Invitar**: escribe una nota (para quién es), elige el vencimiento y copia el
enlace. Es de **un solo uso**, se muestra una única vez y el código va en el fragmento `#invite=…`, que el navegador
no envía al servidor ni en la cabecera Referer. Mándalo por un canal privado.

Al abrirlo, el invitado elige usuario y contraseña (mínimo 10 caracteres) y entra.

## Lo que puede y no puede hacer un invitado

| Puede | No puede |
|---|---|
| Subir datasets (hasta 100 MB cada uno, 1 GB en total) | Descargar datasets de internet (MNIST, CIFAR…: lo hace el admin) |
| Entrenar en la GPU, 1 trabajo a la vez, hasta 60 min cada uno | Detener Ollama para liberar VRAM (si no cabe, se le avisa) |
| Ver, comparar, exportar y borrar **sus** runs (hasta 300) | Ver runs, datasets o actividad de otros |
| Usar las demos | Entrenar mientras usas la PC, hay un juego abierto, tienes un trabajo o activaste "No disponible" |

Las cuotas se cambian en `.env` (`MLLAB_MAX_JOBS_PER_USER`, `MLLAB_GUEST_JOB_MINUTES`, `MLLAB_GUEST_MAX_RUNS`,
`MLLAB_MAX_UPLOAD_MB_USER`, `MLLAB_STORAGE_MB_USER`).

## Mientras está compartido

- **Admin → Disponibilidad:** el interruptor "No disponible" bloquea a los invitados aunque no estés en la PC.
- **Admin → Usuarios:** "Desactivar" cierra sus sesiones y detiene sus trabajos al instante; "Cerrar sesiones" lo
  obliga a volver a entrar.
- **Admin → Actividad:** entradas, intentos fallidos, trabajos lanzados, exportaciones y borrados.
- Para dejar de compartir: quita el "Share" en la consola de Tailscale (corta la red) y desactiva la cuenta.
