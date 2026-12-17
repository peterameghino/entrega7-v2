# Runbook: pods en CrashLoopBackOff

Categoría: kubernetes

> Documento sintético con fines educativos. Los umbrales y nombres de equipos son ejemplos de una política interna
> ficticia.

## Qué significa

`CrashLoopBackOff` no es la causa de un problema sino un estado: el contenedor arranca, termina (con error o sin él) y
el kubelet lo vuelve a iniciar esperando cada vez más (10 s, 20 s, 40 s, hasta 5 minutos). El pod aparece con muchos
reinicios en la columna `RESTARTS` de `kubectl get pods`.

## Diagnóstico

1. **Ver el motivo de la última terminación.** `kubectl describe pod <pod> -n <namespace>` muestra en `Last State` el
   `Reason` y el `Exit Code` del contenedor que falló.
2. **Leer los logs del intento anterior.** `kubectl logs <pod> -n <namespace> --previous` muestra la salida del
   contenedor que se cayó; sin `--previous` se ven los logs del intento actual, que suele estar vacío.
3. **Revisar los eventos.** `kubectl get events -n <namespace> --sort-by=.lastTimestamp` muestra fallas de montaje de
   volúmenes, secretos inexistentes o probes que fallan.

## Causas frecuentes según el exit code

| Exit code | Significado habitual | Primera acción |
|---|---|---|
| 1 | Error de la aplicación al iniciar (configuración, dependencia caída) | Leer `--previous` y validar variables y secretos |
| 137 | El proceso recibió SIGKILL; con `Reason: OOMKilled` superó el límite de memoria | Revisar `resources.limits.memory` y el consumo real |
| 139 | Segmentation fault dentro del contenedor | Escalar al equipo dueño de la imagen |
| 0 | El proceso terminó sin error, pero un Deployment espera un proceso que no termine | Revisar el comando de arranque |

### OOMKilled (exit code 137)

Cuando `kubectl describe` muestra `Reason: OOMKilled`, el contenedor superó su límite de memoria y el kernel lo
terminó. Comparar el límite con el consumo observado (`kubectl top pod`). Política interna de ejemplo: el límite de
memoria debe ser al menos un 30 % mayor que el pico observado en la última semana. No quitar el límite para "resolver"
el problema: un contenedor sin límite puede afectar al resto de los pods del nodo.

## Liveness probe demasiado agresiva

Si el contenedor termina con exit code 137 sin `OOMKilled` y los eventos muestran `Liveness probe failed`, el kubelet
lo está reiniciando porque la probe de liveness falla durante el arranque. Aumentar `initialDelaySeconds` o usar una
`startupProbe` para aplicaciones que tardan en iniciar.

## Escalamiento

Si más del 50 % de las réplicas de un servicio crítico está en `CrashLoopBackOff` durante más de 10 minutos, abrir un
incidente SEV2 y evaluar un rollback a la versión anterior (ver el runbook de rollback de despliegues).
