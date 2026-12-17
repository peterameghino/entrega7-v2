# Runbook: memoria de aplicaciones Java en contenedores

Categoría: kubernetes

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Dos fallas distintas que se confunden

**`java.lang.OutOfMemoryError`** lo lanza la JVM cuando se queda sin heap (o sin Metaspace). El proceso puede seguir
vivo, el contenedor no se reinicia necesariamente y el error queda en los logs de la aplicación.

**`OOMKilled`** lo produce el kernel cuando el contenedor supera `resources.limits.memory`. La JVM no alcanza a escribir
nada: no hay stack trace y los logs se cortan de golpe. El proceso puede morir así con el heap a la mitad, porque el
límite incluye también memoria fuera del heap.

## Qué ocupa memoria fuera del heap

- Metaspace (clases cargadas) y code cache del compilador JIT.
- Pilas de hilos: aproximadamente 1 MiB por hilo. Un pool de 400 hilos reserva unos 400 MiB.
- Buffers directos de NIO, usados por Netty y los clientes HTTP asíncronos.
- Estructuras del recolector de basura y bibliotecas nativas (compresión, criptografía).

## Configuración recomendada

- `-XX:MaxRAMPercentage=70`: el heap máximo es el 70 % del límite del contenedor y queda 30 % para lo demás. El valor
  por defecto es 25 %, que desperdicia memoria.
- `-XX:+ExitOnOutOfMemoryError`: si se agota el heap, el proceso termina y Kubernetes lo reinicia, en lugar de quedar
  vivo y degradado.
- `-XX:MaxDirectMemorySize` explícito: sin esta opción, los buffers directos pueden llegar al tamaño del heap.
- No usar `-Xmx` fijo junto con límites que cambian por entorno: se desalinean.
- Igualar `requests.memory` y `limits.memory`: la memoria no es un recurso comprimible.

## Diagnóstico

1. **Determinar cuál de las dos fallas es.** `Reason: OOMKilled` en `kubectl describe pod` es el kernel. Si en cambio los
   logs de `--previous` contienen `OutOfMemoryError`, es la JVM.
2. **Si es la JVM,** leer el mensaje completo: `Java heap space` es heap; `Metaspace` suele ser una fuga de classloaders;
   `unable to create native thread` es un límite de hilos o de pids; `GC overhead limit exceeded` es un heap casi lleno
   que el recolector no logra liberar.
3. **Si es el kernel,** medir la memoria nativa: arrancar con `-XX:NativeMemoryTracking=summary` y ejecutar
   `jcmd 1 VM.native_memory summary`. La diferencia entre el total comprometido y el RSS del contenedor es memoria de
   bibliotecas nativas.
4. **Obtener un volcado del heap** con `jcmd 1 GC.heap_dump /dumps/heap.hprof` sobre un volumen `emptyDir` con
   `sizeLimit`. El volcado ocupa tanto como el heap usado y contiene datos de usuarios: tratarlo como información
   confidencial y borrarlo en un plazo de 72 horas.

## Fragmentación de glibc

En imágenes basadas en glibc, cada hilo puede usar su propia arena de `malloc`, y el RSS crece sin que crezca el heap.
Definir `MALLOC_ARENA_MAX=2` o usar jemalloc con `LD_PRELOAD`. El síntoma típico es un RSS que sube en escalones durante
días hasta que el kernel termina el proceso, con el heap estable.

## Pausas del recolector y probes

Una pausa larga del recolector deja sin respuesta a la liveness probe y el kubelet reinicia un contenedor sano. El
reinicio se ve como exit code 143 (SIGTERM) o 137 (si no terminó dentro del período de gracia), sin `OOMKilled`.

- Revisar las pausas con `-Xlog:gc*` y buscar eventos `Pause Full`.
- Con heaps mayores que 8 GiB, usar ZGC (`-XX:+UseZGC`), cuyas pausas no dependen del tamaño del heap.
- Con menos de 2 CPU asignadas, la JVM elige el recolector Serial, que detiene todos los hilos: fijar
  `-XX:+UseG1GC` o asignar 2 CPU.
- La liveness probe no debe ejecutar consultas ni asignar memoria: un endpoint que solo responde 200.

## Arranque lento por CPU limitada

La compilación JIT inicial consume mucha CPU. Con un límite de 500m, el arranque puede pasar de 20 a 90 segundos por
throttling. Definir una `startupProbe` con `failureThreshold: 30` y `periodSeconds: 5` (150 segundos de margen), y usar
Class Data Sharing (`-XX:SharedArchiveFile`) para reducir la carga de clases.

## Qué no hacer

- No subir el límite de memoria sin haber determinado si la falla es del heap o de memoria nativa.
- No fijar `MaxRAMPercentage` por encima de 80.
- No dejar activo `NativeMemoryTracking=detail` en producción: agrega entre 5 % y 10 % de sobrecarga.

## Escalamiento

Más de 3 reinicios por hora en el mismo servicio: ticket SEV3 para el equipo dueño. Si hay impacto en clientes, SEV2.
