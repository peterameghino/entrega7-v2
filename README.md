# DevOps Agent

*Agentic AI for DevOps, SRE & Platform Engineering*

Pre-entrega 7 del curso Coderhouse AI Engineering: **API de producción y monitoreo activo** del sistema multi-agente
del Módulo 6.

Una API FastAPI recibe pedidos de investigación de incidentes DevOps, los guarda en Redis, los encola y responde
enseguida con un `job_id`. Un worker aparte ejecuta el equipo de agentes (supervisor, investigación, análisis,
validación y síntesis) y guarda el estado y los checkpoints de LangGraph en Redis. Si la tarea pide una acción que
modifica un servicio, la ejecución se pausa antes de actuar y espera la aprobación de una persona por la API. Cada
ejecución queda trazada en Arize Phoenix con tokens, costo estimado y latencia.

Todo corre en local con `docker compose` (API, worker, Redis y Phoenix). Las acciones son simuladas: el sistema
registra qué se habría ejecutado, pero no ejecuta comandos ni se conecta con clústeres, nubes o sistemas de tickets.
Los incidentes y los runbooks son sintéticos. Para diagnosticar, el worker envía el texto de cada consulta al proveedor
de LLM configurado (ver [Seguridad y privacidad](#seguridad-y-privacidad)).

## Contenido

- [Qué pide la entrega y dónde está](#qué-pide-la-entrega-y-dónde-está)
- [Arquitectura](#arquitectura)
- [Instalación y puesta en marcha](#instalación-y-puesta-en-marcha)
- [Uso de la API](#uso-de-la-api) · [Aprobación humana](#aprobación-humana) ·
  [Estados, persistencia y fallas](#estados-persistencia-y-fallas)
- [Observabilidad con Phoenix](#observabilidad-con-phoenix) · [Cinco pedidos concurrentes](#cinco-pedidos-concurrentes)
- [Evidencia real y su alcance](#evidencia-real-y-su-alcance)
- [Tests](#tests) · [Seguridad y privacidad](#seguridad-y-privacidad) · [Limitaciones](#limitaciones)
- [Base: módulos 1 a 6](#base-módulos-1-a-6) · [Estructura del repositorio](#estructura-del-repositorio)

## Qué pide la entrega y dónde está

| Requisito | Implementación | Comprobación |
|---|---|---|
| API REST asíncrona en Python 3.12 que recibe una tarea, la encola y devuelve un `job_id` | `POST /tasks` en `app/main.py`; guardar y encolar en una sola transacción de Redis (`app/store.py`) | `tests/test_m7_api.py`; carga real: aceptación en 0,5 a 4,0 ms en el servidor |
| Consulta del estado de un job | `GET /tasks/{job_id}` | `tests/test_m7_api.py` |
| Ejecución en segundo plano, sin bloquear el event loop | Worker propio (`app/worker.py`): consumidores `asyncio` sobre una cola en Redis. La API no ejecuta el agente; embeddings y ChromaDB corren en hilos (`asyncio.to_thread`) | `tests/test_m7_worker.py`; durante la carga real `/health` respondió con p95 de 41,2 ms |
| Estado de los jobs en Redis | `app/store.py`: estado, cola, mensajes en proceso y transiciones atómicas | `tests/test_m7_api.py`, `tests/test_m7_worker.py` |
| Checkpoints de LangGraph en Redis | `AsyncRedisSaver` (`langgraph-checkpoint-redis`), `thread_id = job_id` | `tests/test_m7_redis_real.py` contra Redis 8 real; 13 claves de checkpoint en la demostración real |
| Errores capturados: el job pasa a `FAILED` y no queda esperando | `app/worker.py` (error saneado), `app/store.py` (workers caídos) | Tests de error del proveedor, excepción inesperada, worker detenido y corte de Redis; `resultados/m7/interrupcion_redis.json` |
| Instrumentación activa con Arize Phoenix | `app/observability.py`: OpenTelemetry/OpenInference hacia un Phoenix local | `tests/test_m7_observability.py`; [capturas](#capturas-de-phoenix) |
| Trazas de la ejecución y de cada nodo de agente | Árbol `tarea.ejecucion` → `tarea` → `diagnosticar` → `orquestador` → nodos del supervisor y los especialistas → llamadas al modelo | Captura 3 y [tabla por nodo](#dónde-se-concentran-la-latencia-y-los-tokens) |
| Cinco pedidos concurrentes a la API | `prueba_carga.py` | `resultados/m7/carga.json`, `resultados/m7/carga_phoenix.json`, captura 2 |
| Costo por ejecución, calculado con tokens de entrada y salida | Phoenix por span LLM; el worker guarda su propia estimación | Capturas 1 y 2 (USD 0,02 a 0,15 por ejecución) |
| Latencia p95 de la carga concurrente | Panel de métricas de Phoenix | Captura 1 (p95 = 84,73 s) |
| Interrupción obligatoria de las tareas críticas y aprobación externa antes de reanudar | Política `app/hitl.py`; `interrupt()` en `app/graph.py`; `POST /tasks/{job_id}/approve` | `tests/test_m7_hitl.py`, `tests/test_m7_worker.py`; `resultados/m7/hitl_aprobacion.json` y `hitl_rechazo.json` |
| `requirements.txt`, configuración de ejemplo sin credenciales, arranque de Redis y de la API | `requirements.txt` (+ `constraints.txt`), `.env.example`, `docker-compose.yml`, `Dockerfile` | [Instalación](#instalación-y-puesta-en-marcha) |

Además de lo pedido, el servicio incluye: una política de riesgo determinista con verificación de autorización antes de
cualquier efecto, el contexto que ve quien aprueba (con las cifras del modelo que no figuran en el incidente),
recuperación de workers caídos, tolerancia a cortes breves de Redis, efectos idempotentes y el endpoint `/health`.

## Arquitectura

Los colores son solo presentación: gris, cliente y fin; azul, API y worker; violeta, Redis y Phoenix; verde, el paso
que usa el LLM; ámbar, pasos deterministas sin LLM (`aprobacion` espera a una persona).

```mermaid
flowchart TB
    C[Cliente] -- HTTP --> A[API FastAPI]
    A -- "job y cola<br/>(una transacción)" --> R[(Redis 8<br/>AOF)]
    W[Worker<br/>N consumidores] -- "BLMOVE y<br/>checkpoints" --> R
    W -- "trazas OTLP" --> P[Phoenix local]
    W -- ejecuta --> D
    subgraph G [Grafo de la tarea]
        direction TB
        D[diagnosticar<br/>orquestador del Módulo 6] --> E[evaluar_riesgo<br/>política sin LLM]
        E -- "R4: acción crítica" --> H[aprobacion<br/>interrupt]
        E -- "R5: riesgo bajo" --> X[ejecutar_accion<br/>verifica y simula]
        E -- "R1-R3, R6:<br/>sin acción" --> F([fin])
        H -- aprobada --> X
        H -- rechazada --> J[registrar_rechazo]
        X --> F
        J --> F
    end
    classDef ext fill:#eaeef2,stroke:#57606a,stroke-width:2px,color:#1f2328
    classDef svc fill:#ddf4ff,stroke:#0969da,stroke-width:2px,color:#0a3069
    classDef store fill:#fbefff,stroke:#8250df,stroke-width:2px,color:#3b1465
    classDef llm fill:#dafbe1,stroke:#1a7f37,stroke-width:2px,color:#0f3d1c
    classDef det fill:#fff8c5,stroke:#9a6700,stroke-width:2px,color:#4d2d00
    class C,F ext
    class A,W svc
    class R,P store
    class D llm
    class E,H,X,J det
    style G fill:#6e77811a,stroke:#6e7781,stroke-width:1.5px,stroke-dasharray:6 4
    linkStyle default stroke:#6e7781,stroke-width:1.5px
```

- **API** (`app/main.py`): valida con Pydantic, guarda el job y lo encola en una sola transacción de Redis, y responde
  `202`. No ejecuta el agente, así que una tarea de un minuto no ocupa la conexión ni el event loop.
- **Redis** (`app/store.py`): estado de cada job, cola, mensajes en proceso, latidos de los workers, checkpoints y
  efectos. Con AOF es el único almacén que tiene que sobrevivir a un reinicio.
- **Worker** (`app/worker.py`): `WORKER_CONCURRENCY` consumidores (3 por defecto, de 1 a 10) que toman mensajes con
  `BLMOVE` y ejecutan el grafo. Varios workers pueden compartir la cola.
- **Grafo de la tarea** (`app/graph.py`): invoca el orquestador del Módulo 6 como subgrafo y agrega la política de
  riesgo, la aprobación y la acción simulada. El subgrafo hereda el checkpointer, así que la pausa y la reanudación
  cubren todo y reanudar no repite el diagnóstico.
- **Phoenix**: recibe las trazas (OpenTelemetry/OpenInference) y muestra el árbol de cada ejecución, tokens, costo y
  percentiles de latencia.

Decisiones principales:

- Cola propia en Redis (`LPUSH` + `BLMOVE` con una lista de procesamiento por worker) en lugar de Celery, RQ o Arq: el
  mismo Redis guarda estado, cola y checkpoints, y las garantías que importan (transición atómica por cambio de estado,
  mensajes recuperables, decisiones aplicadas una sola vez) quedan en un módulo de menos de 200 líneas
  (`app/store.py`) que se prueba entero.
- El `Trabajo` (estado, resultado, métricas) es el contrato público y el checkpoint es el estado interno del grafo; los
  une `thread_id = job_id` y la API nunca lee checkpoints.
- La espera humana ocurre fuera del worker: la pausa libera al consumidor y la decisión vuelve a encolar el job.
- El modelo diagnostica pero no elige servicio, entorno ni comando: la propuesta sale de un catálogo y del registro
  del incidente, así que una salida defectuosa del modelo no puede convertirse en una acción.

## Instalación y puesta en marcha

Requiere Python 3.12 y, para el servicio, Docker con Compose v2.

```bash
python -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest                    # sin API keys ni Redis; la primera vez descarga la tabla de tokens (1,7 MB)
cp .env.example .env                # Windows PowerShell: Copy-Item .env.example .env
```

Completar en `.env` (excluido de Git; las claves van solo ahí):

| Variable | Descripción |
|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | `openai` o `anthropic`, y un modelo disponible en la cuenta. No hay modelo por defecto |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | La del proveedor elegido |
| `LLM_MAX_TOKENS` | `2048` para el servicio (el diagnóstico estructurado no entra en el valor por defecto, 1024); Compose ya lo fija |
| `LLM_TEMPERATURE`, `LLM_TIMEOUT_S` | Opcionales: temperatura (solo OpenAI; con Anthropic es un error de configuración) y timeout por solicitud (30 s) |
| `REDIS_URL`, `PHOENIX_COLLECTOR_ENDPOINT` | Solo para correr el servicio sin Docker; Compose apunta a sus contenedores |
| `WORKER_CONCURRENCY`, `PHOENIX_PROJECT_NAME`, `WORKER_MAX_LLM_CALLS` | Opcionales: consumidores por worker (3), proyecto de Phoenix (`devops-agent-m7`) y tope de solicitudes al LLM por segmento (24) |

La evidencia publicada se generó con `LLM_PROVIDER=anthropic` y `LLM_MODEL=claude-haiku-4-5`. Sin proveedor, modelo o
clave, los scripts terminan con un mensaje claro y código de salida 2.

Levantar Redis, Phoenix, la API y el worker:

```bash
docker compose --profile setup run --rm ingesta        # una vez: índice de runbooks (descarga ~640 MB de embeddings)
docker compose up -d --build                           # API, worker, Redis y Phoenix
curl http://127.0.0.1:8000/health                      # {"estado":"ok","redis":true,"en_cola":0,"workers_activos":1}
```

La API y su documentación OpenAPI quedan en <http://127.0.0.1:8000/docs> y Phoenix en <http://127.0.0.1:6006>. Todos
los puertos se publican solo en `127.0.0.1` y las claves del LLM llegan solo al worker. Si el `.env` está en otra
carpeta: `DEVOPS_AGENT_ENV_FILE=/ruta/al/.env docker compose up -d`. Otras variables de Compose: `WORKER_CONCURRENCY`,
`PHOENIX_PROJECT_NAME` (por defecto `devops-agent-m7`) y `LLM_MAX_TOKENS`.

Sin Docker: un Redis 8 propio (`REDIS_URL`; el checkpointer necesita los módulos JSON y Query Engine de Redis 8),
`python ingestar.py` una vez, `uvicorn app.main:app` y `python -m app.worker`, con `LLM_MAX_TOKENS=2048` en el `.env`. Para tener trazas hay que indicar
`PHOENIX_COLLECTOR_ENDPOINT` (por ejemplo `http://127.0.0.1:6006/v1/traces`, con Phoenix corriendo).

Cada tarea hace llamadas pagas al LLM: en las ocho tareas reales publicadas fueron entre 8 y 21 solicitudes y entre
USD 0,02 y 0,15 por tarea (ver [Evidencia real](#evidencia-real-y-su-alcance)).

<details>
<summary>Dependencias y versiones fijadas</summary>

`requirements.txt` tiene lo necesario para ejecutar: SDKs de OpenAI y Anthropic, Pydantic, LangChain y LangGraph con
sus checkpointers (SQLite y Redis), ChromaDB, fastembed, tiktoken, el SDK de Pinecone y BM25 (Módulo 4), FastAPI,
uvicorn, redis y la instrumentación de Phoenix. `requirements-dev.txt` agrega pytest, pytest-asyncio, Ruff, mypy, fakeredis, httpx y httpx2.
`httpx2` no es un error de tipeo: es el cliente HTTP que usan las versiones vigentes de los SDKs de OpenAI y Anthropic.

`requirements.txt` incluye `constraints.txt` (`-c constraints.txt`), que fija la versión exacta de cada paquete,
directo o transitivo: las de ejecución son las de las imágenes con las que se validó este módulo, y las de desarrollo,
las que se verificaron sobre ellas. La imagen Docker instala las mismas. Sin ese archivo, una resolución nueva puede
traer versiones que no se probaron, y eso ya pasó: OpenTelemetry 1.46.0 cambió la firma de `get_logger` y FastAPI 0.165
todavía la llama con argumentos posicionales, así que cada request a la API fallaba con `TypeError`. Por eso
`requirements.txt` limita además OpenTelemetry (API y SDK) a la serie 1.45.

El Módulo 7 se probó con Python 3.12, fastapi 0.165.0, uvicorn 0.55, redis 8.2 (cliente redis-py 8.2.0, servidor 8.2.11), langgraph
1.2.25, langgraph-checkpoint-redis 0.6.0, arize-phoenix-otel 0.17.3, openinference-instrumentation-langchain 0.1.90,
OpenTelemetry 1.45.3 y Phoenix 22.1.0. Las versiones de `constraints.txt` se verificaron con Python 3.12: todas en
Windows y las de ejecución en Linux (la imagen).

</details>

## Uso de la API

| Método y ruta | Respuesta | Errores |
|---|---|---|
| `POST /tasks` | `202` `TareaAceptada` (`job_id`, `estado: PENDING`, `estado_url`) y encabezados `Location` y `Server-Timing` | `422`: cuerpo inválido, campo extra, `accion` sin `incidente` o incidente inexistente; `503`: Redis no disponible |
| `GET /tasks/{job_id}` | `200` `Trabajo`: estado, solicitud, resultado, aprobación pendiente, decisión, error seguro, métricas y transiciones | `404`; `422` si el `job_id` no tiene 32 hexadecimales; `503` sin Redis |
| `POST /tasks/{job_id}/approve` | `202`: registra la decisión y vuelve a encolar el mismo job | `404`; `409` con `estado_actual` si el job no está en `WAITING_APPROVAL`; `422` cuerpo inválido; `503` sin Redis |
| `GET /health` | `200` `Salud`: Redis, largo de la cola y workers con latido | `503` con `estado: degradado` si Redis no responde |

Los modelos (`app/schemas.py`) rechazan campos extra. `SolicitudTarea` pide una `pregunta` de 1 a 1000 caracteres y,
opcionalmente, una `accion` (`anotar_incidente`, `reiniciar_despliegue` o `rollback_despliegue`) con el `incidente`
(`INC-NNNN`) sobre el que se pide actuar.

```bash
# Enviar una tarea de solo lectura y consultar su estado
curl -s -X POST http://127.0.0.1:8000/tasks -H "Content-Type: application/json" \
  -d '{"pregunta": "Investigá el incidente INC-1038 y explicá por qué config-sync no puede leer sus secretos, con referencias."}'
# {"job_id": "…", "estado": "PENDING", "creado_en": "…", "estado_url": "/tasks/…"}
curl -s http://127.0.0.1:8000/tasks/<job_id>    # PENDING → RUNNING → DONE, con el diagnóstico en "resultado"
```

## Aprobación humana

Para ver la pausa y la reanudación, enviar una tarea que pida una acción crítica, esperar a `WAITING_APPROVAL` y
decidir:

```bash
curl -s -X POST http://127.0.0.1:8000/tasks -H "Content-Type: application/json" \
  -d '{"pregunta": "Investigá el incidente INC-1051 hasta la causa raíz y proponé los pasos a seguir, con referencias.",
       "accion": "reiniciar_despliegue", "incidente": "INC-1051"}'
curl -s http://127.0.0.1:8000/tasks/<job_id>    # … "estado": "WAITING_APPROVAL", "aprobacion": {propuesta y contexto}
curl -s -X POST http://127.0.0.1:8000/tasks/<job_id>/approve -H "Content-Type: application/json" \
  -d '{"aprobado": true, "operador": "oncall-1", "comentario": "validado por guardia"}'
curl -s http://127.0.0.1:8000/tasks/<job_id>    # DONE, con el efecto simulado; con "aprobado": false termina REJECTED
```

`DecisionAprobacion` tiene `aprobado` (booleano estricto: `"true"` o `1` no valen), `operador`
(`[A-Za-z0-9._-]{1,64}`) y un `comentario` opcional de hasta 500 caracteres. La espera no ocupa ningún worker y
sobrevive a reinicios de la API, el worker y Redis, porque el job y el checkpoint están en Redis.

El nodo `evaluar_riesgo` aplica una política determinista sin LLM (`riesgo-v1`, `app/hitl.py`), en el orden R1, R2,
R3, R6 y después R4 o R5:

| Regla | Condición | Resultado |
|---|---|---|
| R1 | La tarea no pide una acción | Solo lectura: termina sin aprobación |
| R2 | Pide una acción, pero el diagnóstico no quedó `validada` | No se propone ninguna acción |
| R3 | El incidente no identifica un servicio sobre el cual actuar | No se propone ninguna acción |
| R6 | El diagnóstico validado no se refiere al incidente sobre el que se pide actuar | No se propone ninguna acción |
| R4 | La acción modifica un servicio en ejecución (`reiniciar_despliegue`, `rollback_despliegue`) | **Crítica: pausa y aprobación humana obligatoria** |
| R5 | La acción no lo modifica (`anotar_incidente`) | Riesgo bajo: se ejecuta sin aprobación |

Del diagnóstico solo se usa el `tipo` (que depende del validador) y los incidentes que consultó la investigación; el
texto del modelo no entra en la decisión, así que un texto que «aprueba», cita otra regla o nombra otro servicio no
cambia la propuesta ni evita la pausa.

`aprobacion` llama a `interrupt()` y recién después `ejecutar_accion` registra el efecto. Antes de cualquier efecto,
`verificar_autorizacion()` recalcula la política con el catálogo, el registro vigente del incidente y el diagnóstico, y
exige que coincida con lo guardado (regla, nivel, acción, servicio, entorno y comando); si la acción es crítica exige
además una decisión `aprobado: true` sobre la misma acción que se presentó. Una propuesta alterada en el checkpoint, un
riesgo rebajado, un registro que cambió durante la espera o una ruta forzada con `Command(goto=...)` lanzan
`AccionNoAutorizada`: el job termina `FAILED` y no queda ningún efecto.

Quien aprueba ve la acción y su comando simulado, la regla, el diagnóstico validado con sus fuentes, los hechos del
registro del incidente separados del texto del modelo y `cifras_no_verificadas`: los números del diagnóstico que no
figuran en el registro (por ejemplo, el ejemplo de un runbook mezclado con las réplicas reales del incidente). Es
informativa: no autoriza ni bloquea nada.

La acción es simulada: guarda en Redis qué se habría ejecutado (`kubectl rollout restart deployment/orders-api -n
produccion`), quién lo aprobó y cuándo, con `simulada: true`. Un mensaje repetido se descarta antes de ejecutar nada, y
el efecto es idempotente por job: si la acción se volviera a ejecutar para el mismo job, devuelve `repetido: true`.

## Estados, persistencia y fallas

```mermaid
stateDiagram-v2
    [*] --> PENDING: POST /tasks
    PENDING --> RUNNING: un worker lo toma
    RUNNING --> DONE: diagnóstico (validado, sin evidencia suficiente o en un límite) y acción si correspondía
    RUNNING --> WAITING_APPROVAL: acción crítica propuesta
    WAITING_APPROVAL --> PENDING: POST /approve (aprobada o rechazada)
    RUNNING --> REJECTED: decisión negativa aplicada
    RUNNING --> FAILED: falla técnica (proveedor, Redis, worker interrumpido, acción no autorizada)
    DONE --> [*]
    REJECTED --> [*]
    FAILED --> [*]
    classDef activo fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef espera fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef exito fill:#dafbe1,stroke:#1a7f37,color:#0f3d1c
    classDef rechazo fill:#eaeef2,stroke:#57606a,color:#1f2328
    classDef falla fill:#ffebe9,stroke:#cf222e,color:#5c0a12
    class PENDING,RUNNING activo
    class WAITING_APPROVAL espera
    class DONE exito
    class REJECTED rechazo
    class FAILED falla
```

`DONE` incluye los tres resultados de dominio del orquestador (`resultado.diagnostico.tipo`: `validada`,
`evidencia_insuficiente` o `limite`); que la evidencia no alcance es una conclusión válida, no un error. `REJECTED` es
una acción rechazada por una persona (el diagnóstico queda). `FAILED` se reserva para fallas técnicas y lleva un tipo y
un mensaje seguros, sin el texto de excepciones internas.

- **Transiciones atómicas**: cada cambio de estado es un `WATCH`/`MULTI` que verifica el estado de origen. Dos
  aprobaciones simultáneas: una gana y la otra recibe `409`.
- **Cola confiable**: `BLMOVE` pasa el mensaje a `procesando:<worker>` antes de ejecutarlo y se quita al terminar. Un
  mensaje repetido, o de un job que ya no está `PENDING`, se descarta sin ejecutar nada.
- **Checkpoints**: el grafo corre con `durability="sync"`, así que cada paso queda escrito en Redis antes del
  siguiente, y la pausa se reanuda leyendo el mismo hilo (`thread_id = job_id`). Redis corre con AOF
  (`appendfsync everysec`): un corte de energía puede perder el último segundo de escrituras.
- **Errores en segundo plano**: cualquier excepción del grafo (proveedor, Redis, acción no autorizada) termina el job en
  `FAILED` con un error saneado y el consumidor sigue con el próximo mensaje. Al recibir `SIGTERM`, el worker cierra sus
  tareas en curso como `FAILED` (`Cancelada`).
- **Workers caídos**: cada worker renueva un latido (cada 5 s, con vida de 20 s) y revisa los mensajes de los workers
  sin latido. Un job que estaba `RUNNING` pasa a `FAILED` (`WorkerInterrumpido`) y no se reintenta solo, porque
  repetiría llamadas pagas; uno que seguía `PENDING` vuelve a la cola. Esta recuperación la hace otro worker vivo.
- **Cortes de Redis**: el latido sigue intentando cada 5 s, los consumidores reintentan con espera creciente y la API
  responde `503`. Si el
  corte no toca ninguna escritura de la tarea, la tarea termina normalmente; si alcanza un checkpoint, termina `FAILED`
  (`RedisNoDisponible`) cuando Redis vuelve. Ver [Interrupción de Redis](#interrupción-de-redis).

<details>
<summary>Claves de Redis (prefijo <code>devops-agent:</code>, salvo los checkpoints)</summary>

| Clave | Contenido |
|---|---|
| `trabajo:<job_id>` | El `Trabajo` en JSON: estado, solicitud, resultado, aprobación, decisión, error, métricas y transiciones |
| `cola`, `procesando:<worker>` | Mensajes pendientes y los que tiene tomados cada worker |
| `worker:<worker>` | Latido con vencimiento |
| `efecto:<job_id>`, `efectos` | Las acciones simuladas ejecutadas: una por job como máximo |
| `checkpoint:<job_id>:*` y claves auxiliares del saver (`checkpoint_write:*`, `checkpoint_latest:*`) | Checkpoints de LangGraph (`AsyncRedisSaver`), sin el prefijo |

</details>

## Observabilidad con Phoenix

El worker exporta las trazas por OTLP a Phoenix (`arize-phoenix-otel`, procesador por lotes). Los spans de LangGraph,
LangChain y de cada llamada al modelo los genera `openinference-instrumentation-langchain`; el worker agrega la raíz de
cada ejecución y los spans de recuperación de runbooks y de embeddings. El endpoint debe ser un host permitido (por
defecto `127.0.0.1`, `localhost`, `::1` o `phoenix`; `TELEMETRY_ALLOWED_HOSTS` reemplaza la lista): otro host se
rechaza al arrancar, y LangSmith se apaga siempre.

- **Jerarquía**: raíz `tarea.ejecucion` (o `tarea.reanudacion`) → `tarea` → `diagnosticar` → `orquestador` →
  `supervisor`, `investigador`, `analista`, `validador`, `sintetizador` → llamadas al modelo, herramientas y
  `buscar_runbooks` (RETRIEVER → EMBEDDING). Una tarea con aprobación genera dos trazas en la misma sesión.
- **Correlación**: la raíz lleva `tarea.job_id`, `session.id = job_id` y `metadata.worker`; el job guarda el `trace_id`
  de cada segmento en `metricas.segmentos`.
- **Tokens y costo**: los spans LLM llevan los tokens de entrada y salida que informa el proveedor, y Phoenix calcula
  el costo de cada uno con su tabla de precios. La raíz repite los tokens solo como `tarea.tokens_entrada` y
  `tarea.tokens_salida`, para que Phoenix no los cuente dos veces, y lleva la estimación propia del worker
  (`tarea.costo_estimado_usd`, a precio de lista). Son estimaciones, no la facturación del proveedor.
- **Latencia**: la de cada traza en Phoenix es la duración del span raíz, una ejecución del worker sin cola ni espera
  humana. El job guarda además `espera_en_cola_ms`, `ejecucion_ms`, `espera_aprobacion_ms` y `total_ms`.
- **Errores**: una excepción marca la raíz como `ERROR`; el span LLM que falló también.
- **Versión de prompts**: `orquestador-<huella>`, con la huella del código del orquestador (ver
  [huella del código](#huella-del-código)).

Para ver una ejecución: abrir <http://127.0.0.1:6006>, entrar al proyecto (`devops-agent-m7` por defecto) y, en
*Traces*, expandir el árbol; *Metrics* muestra los percentiles de latencia y el costo por intervalo.

## Cinco pedidos concurrentes

`prueba_carga.py` (solo biblioteca estándar) manda 5 pedidos a la vez con una barrera de hilos, espera a que terminen,
consulta `/health` mientras tanto e imprime cada tarea y el resumen. Para reproducirla con 5 consumidores y un proyecto
de Phoenix propio:

```bash
PHOENIX_PROJECT_NAME=devops-agent-m7-carga WORKER_CONCURRENCY=5 docker compose up -d worker
python prueba_carga.py --n 5 --salida carga-nueva.json   # ~1,5 min y ~USD 0,5 con claude-haiku-4-5
```

Después, en Phoenix, el proyecto `devops-agent-m7-carga` muestra las 5 trazas (*Traces*, con costo por ejecución) y el
p95 de latencia del intervalo (*Metrics*). `prueba_carga.py` calcula también los percentiles, con interpolación lineal,
como control cruzado.

### Resultados de la corrida publicada

Corrida del 2026-12-02 con `claude-haiku-4-5`: `resultados/m7/carga.json` y su conciliación con Phoenix en
`resultados/m7/carga_phoenix.json`.

| Medida | Valor | Fuente |
|---|---|---|
| Tareas | 5 de 5 `DONE`, 5 `job_id` distintos, las 5 a la vez (solapamiento máximo 5) | API |
| Resultado de dominio | 2 `validada` (INC-1038, INC-1051), 2 `evidencia_insuficiente` (INC-1060 sin runbook, INC-1063 sin servicio identificado), 1 `limite` (INC-1042) | API |
| Aceptación HTTP | máx. 63,2 ms en el cliente; 0,5 a 4,0 ms en el servidor | medido |
| Espera en cola | 3 a 209 ms | medido |
| **Latencia por ejecución** | mín. 22,3 s · p50 57,8 s · **p95 84,7 s** · máx. 91,2 s | Phoenix y control cruzado (84 729 ms) |
| `/health` durante la carga | 45 consultas, p95 41,2 ms | medido |
| Llamadas y tokens | 73 llamadas; 341 450 de entrada y 25 954 de salida | worker y Phoenix coinciden, traza por traza |
| **Costo** | USD 0,02 a 0,15 por ejecución; USD 0,47 en total | estimado (worker: 0,4712; Phoenix: USD 0,47) |

| # | Incidente | Resultado | Llamadas | Tokens entrada / salida | USD (estimado) | Ejecución | `trace_id` en Phoenix |
|---|---|---|---|---|---|---|---|
| 1 | INC-1042 | `limite` | 21 | 108 981 / 8 266 | 0,1503 | 91,2 s | `7fa4a6ec0cc7759bd8b155493c150143` |
| 2 | INC-1038 | `validada` | 15 | 73 239 / 5 539 | 0,1009 | 57,8 s | `4c993d4c95d76357657ccacbb3c55575` |
| 3 | INC-1051 | `validada` | 13 | 49 654 / 5 635 | 0,0778 | 58,8 s | `8ab8e139bfdebe0fb0e343cd8ef219a0` |
| 4 | INC-1060 | `evidencia_insuficiente` | 16 | 94 770 / 4 642 | 0,1180 | 55,0 s | `53e1a80c8b55d99093ee8df98371f74b` |
| 5 | INC-1063 | `evidencia_insuficiente` | 8 | 14 806 / 1 872 | 0,0242 | 22,3 s | `1344885dca3c2bdded5becd4e2f1a3ad` |

Los tokens y llamadas de cada fila coinciden con los spans LLM de su traza en Phoenix; la ejecución es lo que tarda el
grafo en el worker. Phoenix agrupa las trazas por intervalo (de un minuto en las capturas) y las cinco empezaron en el
mismo minuto, así que el p95 de ese intervalo es el de toda la corrida. Con 5 muestras el p95 queda casi en el máximo:
describe esta corrida, no el comportamiento esperado del servicio.

<details>
<summary><code>job_id</code>, tiempos de aceptación y de cola, y las cinco consultas</summary>

| # | `job_id` | Aceptación cliente / servidor | Espera en cola |
|---|---|---|---|
| 1 | `b23281a347c248148d3f30de39722a25` | 60,9 ms / 0,5 ms | 177 ms |
| 2 | `ada848031cca4a5284e3820ab4e67232` | 62,6 ms / 4,0 ms | 200 ms |
| 3 | `4070cfdacdd0492ebae2c00a8b870e69` | 62,4 ms / 3,3 ms | 191 ms |
| 4 | `48dd78f8f2174c72a20444226963c484` | 63,2 ms / 3,8 ms | 209 ms |
| 5 | `61d9c9c809bd48c7be9f6bd4dd517286` | 60,4 ms / 1,7 ms | 3 ms |

La aceptación del cliente incluye la red local y el cliente HTTP; la del servidor (`Server-Timing`) es solo guardar y
encolar en Redis. Las consultas exactas son `PREGUNTAS` de `prueba_carga.py`, en este orden:

1. «Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias.»
2. «Investigá el incidente INC-1038 y explicá por qué config-sync no puede leer sus secretos, con referencias.»
3. «Investigá el incidente INC-1051 hasta la causa raíz y proponé los pasos a seguir, con referencias.»
4. «Investigá el incidente INC-1060 y proponé los pasos a seguir según los runbooks, con referencias.»
5. «Investigá el incidente INC-1063 y decí si la evidencia alcanza para un diagnóstico, con referencias.»

</details>

### Capturas de Phoenix

Tomadas del Phoenix local de esta misma corrida (`screenshots/`, horario GMT-3), sin modificar.

1. Métricas del proyecto de carga: 5 trazas sin errores, p95 = 84,73 s y costo del intervalo (USD 0,34 de prompt +
   USD 0,13 de completion).

   ![Phoenix: métricas de la prueba de carga, latencia p95 y costo](screenshots/01-metricas-carga-p95-y-costo.png)

2. Las 5 trazas con su latencia, tokens y costo por ejecución (USD 0,12 · 0,10 · 0,08 · 0,15 · 0,02).

   ![Phoenix: trazas de la prueba de carga con costo por ejecución](screenshots/02-trazas-costo-por-ejecucion.png)

3. Una traza jerárquica (INC-1051): `tarea.ejecucion` → `tarea` → `diagnosticar` → `orquestador` → `supervisor` → … →
   `ChatAnthropic`, con su costo total y la respuesta validada. La captura muestra el comienzo del árbol; los nodos de
   los especialistas siguen más abajo en la misma traza.

   ![Phoenix: árbol de una traza](screenshots/03-traza-jerarquica.png)

4. Atributos de la raíz: `session.id` y `tarea.job_id` iguales al `job_id` de la API, versión de prompts, worker, tokens,
   costo y riesgo.

   ![Phoenix: correlación de la traza con el job](screenshots/04-traza-correlacion-job.png)

### Dónde se concentran la latencia y los tokens

Phoenix guardó 924 spans de esta corrida, entre ellos las 73 llamadas al modelo. La tabla suma las cinco trazas y asigna
cada llamada al nodo del orquestador del que depende. Se obtuvo con consultas de solo lectura (SQLite) sobre una copia
de la base de Phoenix de esa corrida, y sus totales coinciden con los de las tablas anteriores. El repositorio no
incluye esa base, sino el resumen por traza exportado con la API REST de Phoenix (`carga_phoenix.json`) y las capturas,
así que esta tabla no se puede recalcular solo con sus archivos.

| Nodo | Llamadas | Tokens de entrada | Tokens de salida | Tiempo en el modelo |
|---|---|---|---|---|
| `analista` | 26 | 196 731 (57,6 %) | 14 005 (54,0 %) | 140,9 s |
| `investigador` | 25 | 106 962 (31,3 %) | 6 565 (25,3 %) | 78,9 s |
| `supervisor` | 20 | 34 689 (10,2 %) | 5 195 (20,0 %) | 59,5 s |
| `sintetizador` | 2 | 3 068 (0,9 %) | 189 (0,7 %) | 2,8 s |
| `validador` y `cierre` | 0 | 0 | 0 | sin LLM |
| Total | 73 | 341 450 | 25 954 | 282,1 s |

La latencia está en las llamadas al modelo: suman 282,1 s de los 285,2 s que duran las raíces (99 %). Las 22 búsquedas
de runbooks, con su embedding, suman 1,4 s. Son sumas de tiempos de ejecución, no de reloj: las cinco tareas corrieron
a la vez y la corrida completa duró unos 92 s. El `analista` consume más de la mitad de los tokens porque es un subgrafo
ReAct que vuelve a enviar el contexto acumulado en cada llamada.

## Evidencia real y su alcance

Las cifras salen de ocho tareas reales con un solo modelo (Anthropic `claude-haiku-4-5`), sin errores del proveedor:

| Ejecución | Tareas | Solicitudes | Tokens (entrada / salida) | USD estimados |
|---|---|---|---|---|
| Primera tarea real, solo lectura (`resultados/m7/prueba-real-1.json`) | 1 | 16 | 83 849 / 7 041 | 0,1191 |
| Aprobación tras reinicio (`resultados/m7/hitl_aprobacion.json`) | 1 | 11 | 37 134 / 4 432 | 0,0593 |
| Rechazo tras reinicio (`resultados/m7/hitl_rechazo.json`) | 1 | 9 | 25 768 / 3 079 | 0,0412 |
| Prueba de carga (`resultados/m7/carga.json`) | 5 | 73 | 341 450 / 25 954 | 0,4712 |

- El tope configurado es de 24 solicitudes al LLM por segmento de ejecución (`WORKER_MAX_LLM_CALLS`, de 1 a 100), con
  cada reintento contado como una solicitud. El cierre `limite` no exige agotarlo: el supervisor no delega lo que la
  ejecución ya no puede pagar y cierra antes. La tarea de INC-1042 terminó en `limite` con 21 llamadas; `carga.json`
  no guarda la causa del cierre.
- El costo es una estimación a precio de lista (Phoenix y el worker coinciden al centavo) y cambia con el pedido, el modelo y los
  precios. Los rangos describen estas ocho tareas, no una garantía para otra cualquiera.

### Pausa, reinicio y aprobación

Corrida con el stack de Docker y el LLM real; ambas demostraciones usan INC-1051:

| Paso | Aprobación (`reiniciar_despliegue`) | Rechazo (`rollback_despliegue`) |
|---|---|---|
| Hasta la pausa | `WAITING_APPROVAL` por R4 tras 11 llamadas; 13 claves de checkpoint; ningún efecto | `WAITING_APPROVAL` por R4 tras 9 llamadas; ningún efecto |
| Reinicio | `docker compose stop api worker` y `start`; Redis sigue corriendo | Se detienen API y worker, se reinicia Redis (recupera el estado desde el AOF) y se vuelven a iniciar |
| Después | `GET` devuelve el mismo job en `WAITING_APPROVAL` | Ídem |
| Decisión | `aprobado: true` → `202`; una segunda aprobación → `409` (`estado_actual: RUNNING`) y una aprobación tardía, ya en `DONE` → `409` | `aprobado: false` → `202` |
| Continuación | El mismo `job_id` termina `DONE`; lo reanuda otro worker con 0 llamadas al LLM y otra traza en la misma sesión | El mismo `job_id` termina `REJECTED`, también desde otro worker y sin llamadas |
| Efecto | Exactamente uno: `kubectl rollout restart deployment/orders-api -n produccion`, `aprobado_por: oncall-1`, `simulada: true` | Ninguno; el total de efectos no cambia |

El camino sin aprobación también se probó con el LLM real: una tarea de solo lectura (R1) sobre INC-1042 y las cinco de
la carga terminaron en `DONE` sin pasar por `WAITING_APPROVAL`. Los tests repiten los tres caminos con un modelo
simulado, incluido el de riesgo bajo (R5).

### Interrupción de Redis

Verificación determinista con el worker, el checkpointer, el almacén y la API reales contra un Redis 8.2.11
descartable y el modelo simulado de los tests: sin proveedor, claves ni costo (`tests/m7_interrupcion.py`, resultado en
`resultados/m7/interrupcion_redis.json`). Con un corte que alcanza un checkpoint, el job termina `FAILED` y no queda
esperando; con uno que no toca escrituras de la tarea, la tarea termina normalmente.

<details>
<summary>Cómo se reproduce y resultado de cada caso</summary>

```bash
docker run -d --name m7-redis-interrupcion -p 127.0.0.1:6390:6379 redis:8.2 redis-server --appendonly yes
python -m tests.m7_interrupcion --contenedor m7-redis-interrupcion --url redis://127.0.0.1:6390/0 \
    --salida interrupcion-nueva.json
docker rm -f -v m7-redis-interrupcion
```

| Caso | Corte | Resultado |
|---|---|---|
| A. Mientras el modelo responde | 1,9 s sin Redis, sin escrituras de la tarea en ese lapso | `DONE` (`validada`), 11 llamadas y 1100 / 220 tokens, igual que sin corte; sus 13 checkpoints se leen del Redis reiniciado |
| B. Alcanza un checkpoint | 9,0 s sin Redis, con 2 llamadas hechas | `FAILED` con `RedisNoDisponible` al volver Redis (`PENDING → RUNNING → FAILED`, sin reintento), sin efecto y con el mensaje liberado; latido y consumidor siguen vivos |
| API durante el corte | | `/health` y `POST /tasks` responden `503` en unos 2 s, sin colgarse |
| Después | | `/health` `200`, `POST /tasks` `202` y la tarea nueva termina `DONE` en el mismo worker |

</details>

### Procedencia

La prueba de carga y las demostraciones de aprobación y rechazo se hicieron con el LLM real antes de las dos últimas
correcciones del servicio: la verificación de autorización previa a cualquier efecto (`verificar_autorizacion()` y la
regla R6) y la tolerancia a cortes de Redis. Las cifras, resultados y capturas se conservan tal como se obtuvieron y no
se repitieron con la revisión final, para no gastar más llamadas pagas. Sobre esa revisión se comprobó, sin proveedor:

- Las cinco tareas de la carga no pedían ninguna acción, así que la autorización no interviene en ellas.
- Las dos propuestas reales de las demostraciones se recalculan con la política actual y conservan regla, acción,
  servicio y comando (`test_published_real_hitl_evidence_still_satisfies_the_stricter_policy`).
- La revisión final se reconstruyó como imagen de Docker y se ejercitó con Redis, Phoenix, API y worker reales, pero con
  respuestas deterministas del modelo: salud, tarea asíncrona, pausa por R4, reinicio del worker durante la espera,
  aprobación, rechazo, duplicados y trazas con tokens que concilian con el worker. Ese worker fue un script aparte, con
  un modelo simulado, que no está en el repositorio. El punto de entrada `python -m app.worker` de la revisión final no
  se ejecutó con un proveedor real.
- La interrupción de Redis se probó solo con modelo simulado.

#### Huella del código

La versión de prompts de las trazas y la evidencia del orquestador llevan la huella del código que las produjo:
`b9668326adc33433` (se ve en la captura 4). La huella cubre el código del orquestador (`state.py`, `graph.py`,
`agents/` y `agent/`); el código del orquestador entregado difiere de esa versión solo en la redacción de un
comentario de `state.py`: las sentencias que se ejecutan son las mismas, pero como la huella compara bytes, es
`947001797792e85e`. Una corrida nueva registra `orquestador-947001797792e85e`, y
`python verificar_orquestador.py --recalcular resultados/orquestador` avisa en cada caso que la traza se generó con otra
versión del código. Los tests fijan las dos huellas para detectar cualquier otro cambio.

## Tests

```bash
ruff check .              # lint
ruff format --check .     # formato
mypy                      # tipos del código de la aplicación
python -m pytest          # 725 tests, sin API keys ni Redis (3 más se saltean: ver abajo)
```

La suite no llama a ningún LLM ni a Pinecone reales y no usa el modelo de embeddings: los modelos están simulados y el
grafo, las herramientas, ChromaDB y SQLite son reales. Algunos tests usan el tokenizador real, que tiktoken descarga la
primera vez. El workflow `.github/workflows/ci.yml` ejecuta los cuatro comandos con Python 3.12 en cada push y pull
request a `main`.

Los tests del servicio (`tests/test_m7_*.py`) usan fakeredis, el `TestClient` de FastAPI y spans reales de
OpenTelemetry en memoria:

| Archivo | Qué cubre |
|---|---|
| `test_m7_api.py` | Envío y consulta, `job_id` independientes en cinco pedidos seguidos, códigos de error, `503` sin colgarse, flujo de aprobación con decisiones duplicadas o en conflicto, error seguro de un job `FAILED`, contrato OpenAPI |
| `test_m7_worker.py` | Los seis estados, la pausa antes de cualquier efecto, aprobación y rechazo, error del proveedor y excepción inesperada a `FAILED`, worker detenido a mitad de tarea, tareas simultáneas aisladas, mensajes huérfanos, efecto idempotente |
| `test_m7_hitl.py`, `test_m7_autorizacion.py` | Política de riesgo, contexto de aprobación y frontera de autorización: propuestas alteradas, riesgo rebajado o texto del modelo que «aprueba» fallan cerrados sin efecto, y la evidencia real se recalcula con la política actual |
| `test_m7_observability.py` | Trazas jerárquicas aisladas por tarea con tareas simultáneas, tokens que concilian exactamente, raíz `ERROR` en un job fallido |
| `test_m7_corte_redis.py` | Cortes de Redis simulados: el latido sobrevive y un corte que alcanza un checkpoint termina `FAILED` |
| `test_m7_redis_real.py` | Con un Redis 8 real: pausa, decisión y reanudación, cada una en un proceso nuevo que solo comparte Redis |

Los 3 tests de `test_m7_redis_real.py` se saltean salvo que `M7_REDIS_URL` apunte a un Redis 8 de pruebas:

```bash
docker compose up -d redis
M7_REDIS_URL=redis://127.0.0.1:6379/0 python -m pytest tests/test_m7_redis_real.py   # 3 tests, ~1 min
```

## Seguridad y privacidad

- Las claves solo se leen del entorno (`.env`, excluido de Git y de la imagen por `.dockerignore`), llegan solo al
  worker y se manejan como `SecretStr`; los errores de los proveedores se sanean y la API nunca expone el texto de una
  excepción interna.
- La API valida toda entrada con Pydantic. No tiene autenticación: está pensada para correr en local, con los puertos
  publicados solo en `127.0.0.1`. El `operador` de una aprobación es un dato declarado, no una identidad verificada, y
  Phoenix también corre sin autenticación.
- Ninguna acción se ejecuta de verdad: el catálogo tiene tres acciones simuladas y solo se registran en Redis. Las
  herramientas de los agentes son de solo lectura y lo que devuelven se trata como dato, nunca como instrucción.
- Quedan en la máquina, sin cifrar: los jobs (pregunta y resultado), los checkpoints, las trazas con preguntas y
  respuestas y los efectos simulados, en los volúmenes de Redis y Phoenix. La imagen corre con un usuario sin
  privilegios.
- Sale hacia el proveedor de LLM configurado: el pedido, los registros de incidentes y fragmentos de runbooks que los
  agentes consultan, y los artefactos intermedios del orquestador. Con datos sensibles reales habría que revisar las
  condiciones de ese proveedor.
- No salen: los embeddings (se calculan localmente con fastembed) ni la telemetría. LangSmith se apaga aunque el
  entorno lo active, Phoenix y ChromaDB tienen la telemetría desactivada y el destino de las trazas se valida contra
  hosts locales. Pinecone no forma parte del servicio.
- ChromaDB se usa solo embebido (`PersistentClient`): chromadb 1.5.9 tiene cuatro vulnerabilidades publicadas sin
  parche que afectan solo al modo servidor HTTP, que no se usa. Es lo único que reporta `pip-audit` sobre una
  instalación limpia de `requirements-dev.txt` y sobre la imagen. El `Dockerfile` actualiza pip (`pip>=26.2`) antes de
  instalar nada, porque la imagen base traía una versión con vulnerabilidades conocidas.

## Limitaciones

- Validar no es acertar: el validador exige que cada hipótesis esté citada y rotulada como no confirmada, no que sea la
  causa correcta. Por eso una persona aprueba toda acción crítica.
- Sin autenticación ni autorización en la API ni en Phoenix: es un servicio local. Antes de exponerlo habría que
  autenticar a quien aprueba y restringir quién puede aprobar qué.
- La prueba de carga es de 5 pedidos en una sola corrida: el p95 de 5 muestras es casi el máximo y no mide el
  comportamiento a escala. La latencia la domina el LLM (de 22 a 91 s por tarea) y con más pedidos que consumidores la
  espera en cola crece. Costos y llamadas son de ocho tareas con un solo modelo; otros modelos o proveedores no se
  probaron con el servicio.
- La evidencia con el LLM real no se repitió con la revisión final del servicio (ver [Procedencia](#procedencia)).
- Un único Redis, sin réplicas ni copias de seguridad; AOF con `everysec` puede perder el último segundo. La
  recuperación de tareas depende de que quede algún worker vivo, y solo se probó con cortes de 2 y 9 s y con el modelo
  simulado. Un corte más largo que la vida del latido (20 s) puede hacer que otro worker dé por interrumpidas las
  tareas de un worker que seguía vivo. El worker necesita Redis para arrancar.
- Una tarea interrumpida no se retoma sola. La cola no tiene prioridades ni vencimiento: un job en `WAITING_APPROVAL`
  espera indefinidamente.
- `langgraph-checkpoint-redis` necesita Redis 8 (o Redis Stack) y solo usa la base 0.
- Las versiones de `constraints.txt` se verificaron con Python 3.12; en otra versión o plataforma puede faltar alguna.
  Al estar fijadas no reciben parches solas: actualizarlas es un paso explícito, que vuelve a pasar todas las
  verificaciones.

## Base: módulos 1 a 6

El paso `diagnosticar` es el orquestador multi-agente jerárquico del Módulo 6, que usa a su vez el RAG local, el
agente y los clientes de los módulos anteriores. Un supervisor (LLM con salida `Literal`, limitado por reglas
deterministas de topes, progreso y presupuesto) delega en un investigador y un analista; un validador sin LLM aprueba
el diagnóstico contra la evidencia real y el sintetizador solo compone contenido ya validado; si la evidencia no
alcanza, `cierre` dice qué falta. Estos son los nodos que aparecen bajo `orquestador` en las trazas de Phoenix.

<details>
<summary>Grafo del orquestador (salida de <code>python orquestador.py --grafo</code>)</summary>

Verde: nodos que usan el LLM; ámbar: nodos deterministas; azul: el supervisor. Los colores son presentación.

```mermaid
graph TD;
	%% Topología: salida de `python orquestador.py --grafo`. Estilos (classDef, class, linkStyle): solo presentación.
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	validador(validador)
	sintetizador(sintetizador)
	cierre(cierre)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista -.-> supervisor;
	analista -.-> validador;
	investigador --> supervisor;
	sintetizador -.-> __end__;
	sintetizador -.-> cierre;
	supervisor -.-> analista;
	supervisor -.-> cierre;
	supervisor -.-> investigador;
	supervisor -.-> sintetizador;
	validador --> supervisor;
	cierre --> __end__;
	classDef default fill:#ffffff,stroke:#57606a,stroke-width:2px,color:#1f2328,line-height:1.2
	classDef first fill:#eaeef2,stroke:#57606a,stroke-width:2px,color:#1f2328
	classDef last fill:#eaeef2,stroke:#57606a,stroke-width:2px,color:#1f2328
	classDef coord fill:#ddf4ff,stroke:#0969da,stroke-width:2px,color:#0a3069
	classDef llm fill:#dafbe1,stroke:#1a7f37,stroke-width:2px,color:#0f3d1c
	classDef det fill:#fff8c5,stroke:#9a6700,stroke-width:2px,color:#4d2d00
	class supervisor coord
	class investigador,analista,sintetizador llm
	class validador,cierre det
	linkStyle default stroke:#6e7781,stroke-width:1.5px
```

</details>

Los módulos anteriores siguen funcionando con la misma instalación y el mismo `.env`, pero no forman parte de lo que se
evalúa en esta entrega:

| Módulo | Qué aporta | Entrada |
|---|---|---|
| 1 | Cliente asíncrono de OpenAI y Anthropic, normal y streaming, con reintentos y errores propios | `main.py` |
| 2 | Extracción de entidades técnicas con LCEL y salida Pydantic | `ejemplo_extraccion.py` |
| 3 | RAG local: embeddings locales, ChromaDB, citas verificadas y abstención | `ingestar.py`, `ejemplo_rag.py` |
| 4 | RAG híbrido con Pinecone Serverless y BM25; Precision@5 y Recall@5 | `ingestar_pinecone.py`, `consultar_hibrido.py`, `evaluate.py` |
| 5 | Agente ReAct con LangGraph, herramientas de solo lectura y memoria SQLite | `agente.py` |
| 6 | Orquestador multi-agente jerárquico | `orquestador.py`, `demo_orquestador.ipynb` |

<details>
<summary>Comandos y evidencia guardada de los módulos 1 a 6</summary>

```bash
python main.py --mode stream                # Módulo 1 (--mode normal | stream; --provider, --model, --prompt)
python ejemplo_extraccion.py                # Módulo 2 (--archivo texto.txt para un texto propio)
python ingestar.py && python ejemplo_rag.py # Módulo 3: indexa data/ en chroma_db/ (~640 MB la primera vez) y consulta
python ingestar_pinecone.py                 # Módulo 4: índice en Pinecone (necesita PINECONE_API_KEY)
python consultar_hibrido.py "¿Qué significa exit code 137 en un pod?"
python evaluate.py --modo todos             # Precision@5 y Recall@5: híbrida, semántica y léxica
python comparar_pesos.py --verificar resultados/comparacion_pesos.json   # sin credenciales
python agente.py --thread demo "Investigá el incidente INC-1042 hasta la causa y proponé los pasos a seguir, con referencias."
python verificar_agente.py --recalcular resultados/agente                # sin LLM
python orquestador.py --thread demo6 "Investigá el incidente INC-1042 hasta la causa raíz y proponé los pasos a seguir, con referencias."
python orquestador.py --grafo               # diagrama Mermaid del grafo compilado; sin credenciales
python verificar_orquestador.py --recalcular resultados/orquestador      # sin LLM
```

`orquestador.py` acepta `--thread`, `--traza`, `--historial`, `--reanudar`, `--max-pasos` (24) y `--max-llamadas` (24,
reintentos incluidos); sale con `0` si la consulta terminó, `2` por configuración, entrada o índice inválidos y `1` por
un error del proveedor. En el cliente del Módulo 1, `LLM_MAX_RETRIES` (3) fija los reintentos ante errores transitorios;
el orquestador usa dos intentos por llamada, fijos en el código.

Evidencia guardada: `resultados/orquestador/` (Módulo 6, `claude-haiku-4-5`): INC-1042 con los dos especialistas
termina `validada` en 11 solicitudes, otro proceso recupera ese hilo desde SQLite sin LLM, e INC-1060, que ningún
runbook cubre, termina en `evidencia_insuficiente` en 17; las cinco corridas anteriores, que fallaron, se conservan sin
editar en `resultados/orquestador/historial/`. El notebook `demo_orquestador.ipynb` muestra el grafo, una ejecución
determinista con modelo simulado y esa evidencia. `resultados/agente/` (Módulo 5): cinco casos reales resueltos con 11
llamadas. Módulo 4: con `golden_set.json` la búsqueda híbrida 0.5/0.5 obtuvo Recall@5 0.90 y Precision@5 0.24 (máximo
posible 0.28); con el corpus ampliado (`data_ampliado/`, `benchmark/`), Recall@5 0.983 frente a 0.933 (semántica) y
0.883 (léxica); `verificar_llm.py` comprobó 12 de 12 casos con el LLM real.

Limitaciones heredadas: OpenAI se probó solo contra un servidor local simulado; el cliente usa solo Chat Completions;
la extracción valida la forma, no que la criticidad sea la que elegiría una persona; el umbral del RAG está calibrado
con los runbooks de `data/`; las métricas del Módulo 4 salen de conjuntos chicos (5 y 20 preguntas); Pinecone es
eventualmente consistente; SQLite (Módulos 5 y 6) es para un usuario local.

Versiones: los Módulos 1 a 4 se probaron con openai 3.55, anthropic 2.10, pydantic 2.14, langchain-core 1.8,
langchain-openai 1.8, langchain-anthropic 1.7.10, chromadb 1.5.9, fastembed 0.9.1, tiktoken 0.14, pinecone 10.3,
langchain-classic 1.1, langchain-community 0.4.2, langchain-text-splitters 1.2 y rank-bm25 0.2.2; los Módulos 5 y 6,
con langgraph 1.2.25, langgraph-checkpoint-sqlite 3.1.3, aiosqlite 0.22.1, langchain-core 1.8.5, langchain-openai
1.8.5, langchain-anthropic 1.7.13, openai 3.61 (3.62 en el Módulo 6) y anthropic 2.16. La lista exacta que instala el
proyecto está en `constraints.txt`.

</details>

## Estructura del repositorio

```
app/                     Servicio del Módulo 7
  main.py                API FastAPI: /tasks, /tasks/{id}, /tasks/{id}/approve, /health
  schemas.py             Modelos Pydantic de la API y del job (estados, métricas, transiciones)
  store.py               Redis: estado del job, cola confiable, latidos y recuperación
  worker.py              Worker: consumidores acotados, checkpoints en Redis, errores seguros
  graph.py               Grafo de la tarea: orquestador como subgrafo, riesgo, aprobación y acción
  hitl.py                Política de riesgo, catálogo de acciones simuladas y contexto de aprobación
  observability.py       Phoenix: registro, raíz de cada ejecución, recuperación y embeddings, costo
  config.py              Configuración del servicio desde el entorno
Dockerfile, .dockerignore, docker-compose.yml   Imagen y stack local (API, worker, Redis, Phoenix)
prueba_carga.py          Prueba de carga concurrente (solo biblioteca estándar)
screenshots/             Capturas reales de Phoenix de la prueba de carga
resultados/m7/           Evidencia real del servicio (carga, aprobación, rechazo, interrupción de Redis)
tests/                   pytest, sin API keys (tests/test_m7_*.py: servicio)
state.py, graph.py, agents/, orquestador.py, verificar_orquestador.py, demo_orquestador.ipynb   Módulo 6: orquestador
agent/, agente.py, verificar_agente.py, incidentes/   Módulo 5: agente ReAct e incidentes sintéticos
rag/, ingestar.py, ejemplo_rag.py, data/   Módulo 3: RAG local y runbooks sintéticos
ingestar_pinecone.py, consultar_hibrido.py, evaluate.py, golden_set.json, comparar_pesos.py, verificar_llm.py,
  data_ampliado/, benchmark/   Módulo 4: RAG híbrido y evaluación
extraction/, ejemplo_extraccion.py   Módulo 2: extracción con LCEL
clients/, main.py, llm_manager.py, config.py, schemas.py, errors.py   Módulo 1 y base compartida
requirements.txt, constraints.txt, requirements-dev.txt, pyproject.toml, .env.example, .gitignore, .github/workflows/ci.yml
```

`chroma_db/` (índice) y `memoria/` (SQLite de los CLI de los Módulos 5 y 6) se generan al ejecutar y no se versionan;
con Docker, el índice, Redis y Phoenix viven en volúmenes.
