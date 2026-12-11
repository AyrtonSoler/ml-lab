# Hacer público el repositorio (portafolio)

Lista para el día que decidas publicarlo. Nada de esto se hace automáticamente.

## Antes

- [ ] `gitleaks detect --log-opts="--all"`: sin hallazgos en todo el historial (última revisión: limpio).
- [ ] Buscar datos personales en el árbol y en el historial (hostnames, IP de la tailnet, rutas de usuario, nombres
      de red). Última revisión: limpio; el único ejemplo de host es genérico (`my-gpu-pc`).
- [ ] **Correo de los commits:** el historial usa tu correo personal como autor. Si prefieres no publicarlo, configura
      el correo `noreply` de GitHub (`git config user.email <id>+<usuario>@users.noreply.github.com`) para los commits
      nuevos y decide si reescribir los anteriores (`git filter-repo --mailmap`), antes del primer push público.
- [ ] Revisar que `.env` no esté versionado (`git ls-files | grep -i env` debe mostrar solo `.env.example`).
- [ ] Licencia: MIT, con tu nombre (ya está en `LICENSE`).
- [ ] `local-llm-node` **no** se publica junto con este repo: contiene datos de tu red.

## README para el portafolio

- [ ] Capturas o GIF de: red 2D aprendiendo, constructor de redes en vivo, mapas de atención, agente jugando, dibujo
      con Grad-CAM, espacio latente.
- [ ] Sección de arquitectura (ya está) y enlace a [seguridad.md](seguridad.md).
- [ ] Enlace a la demo estática, si se publica (ver abajo).

## Demo pública sin tu PC

Pendiente para después de la fase de UX/UI. La idea: un build estático del frontend en GitHub Pages con un "modo
demo" que reproduce runs pregrabados (métricas y vistas guardadas) y ejecuta en el navegador las demos que no
necesitan servidor (fronteras 2D, dígitos con un modelo exportado a ONNX). Así nadie de fuera llega nunca a tu GPU.

## Al publicar

1. GitHub → Settings → General → Change visibility → Public.
2. Activar *Secret scanning* y *Push protection* (Settings → Code security).
3. Revisar que el CI (`ci.yml`: gitleaks, ruff, pytest y build) pase en verde.
