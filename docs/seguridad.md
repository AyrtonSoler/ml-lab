# Seguridad

ML Lab corre en una máquina personal y está pensado para compartirse con unas pocas personas de confianza. Este
documento resume el modelo de amenazas, los controles y la última revisión.

## Modelo de amenazas

| Quién | Qué no debe poder hacer |
|---|---|
| Alguien de internet | Llegar al laboratorio en absoluto |
| Un dispositivo de la tailnet sin cuenta | Usar la API, el WebSocket o ver datos |
| Un invitado | Ejecutar código propio, leer archivos del host, ver lo de otros, llegar a SSH/Ollama, usar la GPU mientras el dueño la usa, agotar disco o GPU indefinidamente |
| Una página web maliciosa que visita un usuario con sesión | Actuar en su nombre (CSRF, WebSocket entre orígenes, clickjacking) |

## Controles

**Red**
- El servidor escucha solo en `127.0.0.1` (la CLI avisa si se le pide otra interfaz). El acceso remoto pasa por un
  túnel SSH o por Tailscale Serve (HTTPS). Nunca Funnel.
- Los invitados de Tailscale quedan limitados a `tcp:443` con un grant para `autogroup:shared`
  ([compartir.md](compartir.md)). El firewall de Windows es una segunda barrera.

**Identidad**
- Cuentas solo por invitación: código aleatorio de 192 bits, de un solo uso, con vencimiento; se guarda solo su hash y
  el enlace lo lleva en el fragmento de la URL (no llega a logs ni a Referer). Canjearlo es atómico.
- Contraseñas con argon2id (mínimo 10 caracteres), tiempo constante si el usuario no existe.
- Sesión: token aleatorio en cookie `HttpOnly`, `Secure`, `SameSite=Strict`; en la base solo su SHA-256; vence en 12 h.
  Cambiar la contraseña o desactivar la cuenta cierra todas sus sesiones (el WebSocket revalida la sesión con cada
  mensaje del cliente y se cierra al fallar).
- CSRF: token por sesión en `X-CSRF-Token` en toda escritura, y verificación de `Origin` (también en el WebSocket).
- Límite de intentos por cliente y usuario (y global por usuario, más laxo) en el login, y por cliente al canjear
  invitaciones.

**Autorización**
- Toda ruta salvo `/api/health`, login y canje exige sesión. Las de administración exigen rol admin.
- Runs y datasets se buscan siempre filtrando por dueño; "no existe" y "no es tuyo" responden igual (404) para no
  revelar identificadores. Lo mismo para continuar desde un run (`init_from`), exportar, generar, explicar y
  decodificar.
- El WebSocket solo entrega mensajes de runs que el usuario puede ver.

**Ejecución**
- No se ejecuta código del usuario: solo trabajos de un catálogo fijo, con configuración validada por esquemas
  estrictos (`extra=forbid`, rangos acotados, identificadores con patrón).
- Los modelos se definen como un grafo JSON validado, con inferencia de formas, límite de parámetros y estimación de
  VRAM antes de entrenar.
- Pesos con `torch.load(weights_only=True)`; ningún pickle de usuarios. Los NPZ se cargan con `allow_pickle=False`.
- Subidas: solo formatos de datos, tamaño limitado mientras llega el archivo, ZIP de imágenes leídos en memoria (nunca
  extraídos a disco) con límites de archivos y de tamaño descomprimido, nombres saneados, cuota por usuario.
- Cada trabajo corre en su propio proceso; los invitados tienen 1 trabajo a la vez, tiempo máximo por trabajo
  (se detiene y conserva lo entrenado) y un máximo de runs guardados.

**Prioridad del dueño**
- Si el dueño usa la PC, hay un juego abierto, el dueño tiene un trabajo o está activo "No disponible", los invitados
  reciben 423 y sus trabajos se pausan. Solo el admin puede detener Ollama para liberar VRAM o descargar datasets de
  internet.

**Navegador**
- CSP estricta (`script-src 'self'`, sin inline), `frame-ancestors 'none'`, `X-Frame-Options: DENY`, `nosniff`,
  `Referrer-Policy: no-referrer`, `Permissions-Policy` (cámara solo propia, para la demo de dibujo; la imagen se
  reduce en el navegador y solo se envía la versión reducida al tamaño de entrada del modelo).
- Los reportes HTML de runs se generan escapando todo valor y se sirven con una CSP que prohíbe scripts.

**Auditoría**
- Se registran entradas, intentos fallidos y bloqueos, canjes de invitación, trabajos lanzados (con dispositivo y si
  tomaron la GPU), límites de tiempo, exportaciones, borrados y acciones del admin. Se ve en Admin → Actividad.

**Repositorio**
- Sin hostnames, IP, rutas personales ni secretos: todo lo de la máquina va en `.env` (ignorado), con
  `.env.example` documentado. `gitleaks` en CI y antes de cada commit.

## Revisión (F7)

Se revisaron todas las rutas, el WebSocket, el servido de archivos estáticos y los flujos nuevos (invitaciones,
panel de admin, exportación, reportes, borrado):

- Todas las rutas con datos exigen sesión; cada acceso a un run o dataset pasa por la comprobación de dueño.
- El servido del frontend resuelve rutas y verifica que queden dentro de la carpeta compilada.
- Borrar un run verifica que su carpeta esté directamente dentro de la de runs y que no esté en ejecución.
- **Corregido:** el límite de intentos del canje de invitaciones usaba una clave global, con la que cualquiera con
  acceso de red podía bloquear todos los canjes. Ahora es por cliente; los códigos son de 192 bits, así que adivinarlos
  no es viable.
- Riesgos aceptados: un invitado puede ocupar la CPU con inferencias cortas (serializadas y con tamaños acotados); la
  identidad de Tailscale (`Tailscale-User-Login`) no se usa para iniciar sesión, la cuenta propia es una segunda capa.
