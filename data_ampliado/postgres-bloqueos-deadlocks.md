# Runbook: bloqueos y deadlocks en PostgreSQL

Categoría: bases-de-datos

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- Errores `ERROR: deadlock detected` con el código SQLSTATE `40P01`.
- Consultas que fallan con `canceling statement due to lock timeout` (SQLSTATE `55P03`).
- Las conexiones se acumulan detrás de una sola transacción lenta: el síntoma visible es el pool agotado, pero la causa
  es un bloqueo.

## Diagnóstico

1. **Encontrar quién bloquea a quién.** `SELECT pid, pg_blocking_pids(pid), wait_event_type, query FROM
   pg_stat_activity WHERE cardinality(pg_blocking_pids(pid)) > 0;`. Un `wait_event_type` igual a `Lock` confirma que
   la sesión espera un bloqueo y no CPU ni disco.
2. **Identificar la raíz de la cadena.** El pid que aparece como bloqueador pero no está bloqueado por nadie es la raíz.
   Terminar sesiones del medio de la cadena no libera nada.
3. **Leer el log del servidor.** Con `log_lock_waits = on`, PostgreSQL registra toda espera mayor que
   `deadlock_timeout` (1 segundo por defecto) con las consultas involucradas.

## Deadlock frente a espera larga

Un deadlock es un ciclo: dos transacciones esperan cada una un bloqueo que tiene la otra. PostgreSQL lo detecta y aborta
una de las dos; la aplicación debe reintentar la transacción completa, no solo la última sentencia. Una espera larga no
es un ciclo: termina cuando la transacción raíz hace `COMMIT` o `ROLLBACK`, y el servidor no la aborta por su cuenta.

## Mitigación

- Cancelar primero la consulta raíz con `pg_cancel_backend(pid)`; usar `pg_terminate_backend(pid)` solo si la sesión
  no responde en 30 segundos.
- Para un deadlock recurrente, acceder a las filas siempre en el mismo orden en todos los caminos de código.
- Las migraciones de esquema fijan `SET lock_timeout = '3s'` antes de un `ALTER TABLE`: si no obtienen el bloqueo
  `ACCESS EXCLUSIVE`, fallan rápido en lugar de encolar a todos los lectores.
- Crear índices en producción con `CREATE INDEX CONCURRENTLY`, que no bloquea las escrituras.

## Qué no hacer

- No subir `deadlock_timeout` para que el error desaparezca: solo demora la detección.
- No ampliar el pool de conexiones: agrega más sesiones a la misma cola de espera.

## Escalamiento

Más de 20 deadlocks por minuto durante 5 minutos es un incidente SEV2 a cargo del equipo dueño de la aplicación, con
apoyo del equipo de bases de datos.
