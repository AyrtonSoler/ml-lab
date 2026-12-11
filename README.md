# ML Lab

Laboratorio visual para construir, entrenar y evaluar modelos de ML, y **ver cómo aprenden en tiempo real**:
curvas, fronteras de decisión, pesos, gradientes y activaciones neurona por neurona.

El mismo código corre en una PC con GPU NVIDIA (CUDA), en una Mac con Apple Silicon (MPS) o en CPU. La interfaz es
web: se usa desde cualquier navegador, y toda la visualización ocurre en el navegador, así que la GPU solo entrena.

```
Navegador ──HTTP/WebSocket──▶ API (FastAPI) ──▶ 1 proceso por entrenamiento (PyTorch, CUDA/MPS/CPU)
   UI React + canvas            sesión, colas,        telemetría con límite de frecuencia,
                                disponibilidad        resúmenes calculados en la GPU
```

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| F0 | Esqueleto: API, autenticación, runner por procesos, telemetría en vivo, MLP de prueba, despliegue en Windows | ✅ |
| F1 | Datasets: carga (CSV/TSV/Parquet/NPZ/ZIP de imágenes), integrados (Iris, Wine, MNIST, CIFAR-10…), tabla virtualizada, perfil por columna, dispersión y correlaciones, editor 2D, recetas de preparación sin leakage | ✅ |
| F2 | ML clásico con pasos visibles: regresión lineal/polinómica/logística por descenso de gradiente, KNN (barrido de k), árbol que crece por niveles, random forest, gradient boosting, XGBoost (CPU o GPU), LightGBM, SVM, Naive Bayes, K-means animado, DBSCAN, PCA, t-SNE iteración por iteración (CPU/MPS/CUDA) y UMAP; matriz de confusión, ROC/PR, residuales e importancia de variables | ✅ |
| F3 | Constructor de redes por capas (densa, convolución, pooling, BatchNorm, dropout, bloques residuales) con inferencia de formas y VRAM; pérdidas, optimizadores, schedulers, L1/L2, early stopping y aumento de datos; vistas en vivo (histogramas de pesos y gradientes, flujo del gradiente, neuronas muertas/saturadas, mapas de activación, filtros, predicciones); checkpoints, seguir entrenando, comparación de runs, búsqueda de hiperparámetros con Optuna y prioridad de GPU sobre Ollama | ✅ |
| F4 | Secuencias con RNN, LSTM, GRU y un Transformer tipo GPT: modelos de lenguaje por caracteres (con generación interactiva y probabilidad de cada carácter), pronóstico de series (contra el pronóstico ingenuo, a un paso y autoregresivo) e imágenes leídas fila por fila; vistas en vivo de la memoria (estados ocultos y compuertas), mapas de atención por capa y cabeza y embeddings de caracteres; datasets de texto | ✅ |
| F5 | Demos «cómo piensa»: agentes que aprenden a jugar (carro y péndulo, serpiente y un juego propio) con DQN, PPO o neuroevolución, viendo la partida, lo que perciben, sus neuronas y el valor de cada acción; dibujar o usar la cámara frente a una red de imágenes con saliencia, Grad-CAM y lo que ve cada capa; autoencoder/VAE con espacio latente navegable; fronteras de varios modelos lado a lado | ✅ |
| F6 | Pulido: exportar modelos a ONNX (con la descripción de la entrada dentro del archivo) y a torch.export (.pt2) para usarlos sin el laboratorio; reporte de cada run en una página HTML imprimible; borrar runs; plantillas por tipo de modelo en cada página | ✅ |
| F7 | Compartir: invitaciones de un solo uso, panel de admin (usuarios, invitaciones, actividad, interruptor «No disponible»), cuotas de invitados (tiempo por trabajo, runs guardados), guía de Tailscale Serve con política que limita a los invitados al puerto 443, revisión de seguridad y lista para publicar el repo | ✅ |
| F8 | UX/UI: revisión visual y de flujo de toda la app (navegación, textos, onboarding, estados vacíos y de error, accesibilidad, modo claro/oscuro, responsive) | con el dueño |

## Uso local (Mac o Linux)

En macOS, XGBoost y LightGBM necesitan el runtime de OpenMP: `brew install libomp`.

```bash
cd backend
uv sync
uv run mllab create-admin <usuario>          # pide la contraseña
MLLAB_COOKIE_SECURE=false uv run mllab serve # http://127.0.0.1:8700
```

Desarrollo del frontend con recarga en caliente (proxy a la API local):

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173
```

## PC con Windows y GPU NVIDIA

Desde la Mac (requiere acceso SSH por llave a la PC):

```bash
scripts/mac/deploy.sh <host-ssh> 'C:\mllab\app' ['C:\ruta\al\status.json']
```

Eso compila el frontend, envía solo los archivos versionados y ejecuta `scripts/windows/install.ps1` en la PC
(entorno con uv, PyTorch con CUDA 13 y prueba de la GPU). Luego, en la PC:

```powershell
cd C:\mllab\app\backend; uv run mllab create-admin <usuario>
# como administrador: arranque automático (tarea programada, sin guardar contraseña)
powershell -ExecutionPolicy Bypass -File C:\mllab\app\scripts\windows\autostart.ps1
```

Para usarlo desde la Mac sin exponer ningún puerto, se abre un túnel SSH:

```bash
ssh -N -L 8701:127.0.0.1:8700 <host-ssh>     # y abrir http://localhost:8701
```

## Seguridad

Pensado para compartirse con gente de confianza sin arriesgar la máquina que lo aloja:

- **Escucha solo en `127.0.0.1`.** El acceso remoto pasa por un túnel SSH o un proxy con TLS (Tailscale Serve); el
  servidor nunca se abre a la red por sí mismo.
- **Autenticación obligatoria** en todas las rutas y en el WebSocket. Contraseñas con argon2id; sesión en una cookie
  `HttpOnly` + `SameSite=Strict`; token CSRF en cada escritura; Origin verificado; límite de intentos de login.
- **Sin ejecución de código del usuario:** solo se ejecutan trabajos del catálogo, con parámetros validados por un
  esquema estricto (`extra = forbid`, rangos acotados).
- **Subidas seguras:** solo formatos de datos (CSV, TSV, Parquet, NPZ sin pickle, ZIP de imágenes que nunca se
  extrae a disco), límite de tamaño aplicado mientras llega el archivo (413), cuota de espacio por usuario y
  conversión a un formato canónico propio. Las descargas de internet (MNIST, CIFAR…) solo las inicia el admin.
- **Aislamiento entre usuarios:** cada quien ve y controla solo sus runs; el admin ve todos.
- **El dueño tiene prioridad.** Si el dueño usa la PC, hay un juego abierto o activó "No disponible", los invitados
  reciben *"El laboratorio no está disponible en este momento"* (HTTP 423) y sus trabajos en curso se pausan hasta
  que la PC queda libre.
- Cabeceras CSP, `X-Frame-Options`, `nosniff`; `gitleaks` en CI y pre-commit; sin hostnames ni datos personales en el
  código (todo va en `.env`, que no se versiona).
- **Solo por invitación:** enlaces de un solo uso que crea el admin; cuotas por invitado y registro de actividad.

Detalle y revisión: [docs/seguridad.md](docs/seguridad.md). Cómo compartirlo por Tailscale: [docs/compartir.md](docs/compartir.md).

## Pruebas

```bash
cd backend && uv run pytest -q && uv run ruff check .
cd frontend && npm run build
```

## Licencia

MIT
