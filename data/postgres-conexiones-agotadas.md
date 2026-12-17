# Runbook: conexiones agotadas en PostgreSQL

Categoría: bases-de-datos

> Documento sintético con fines educativos. Los valores son una política interna de ejemplo, no recomendaciones
> oficiales de PostgreSQL.

## Síntomas

- Las aplicaciones fallan al conectarse con `FATAL: sorry, too many clients already` o
  `FATAL: remaining connection slots are reserved for non-replication superuser connections`.
- La latencia sube y aparecen timeouts del pool de conexiones de la aplicación antes del error.
- El problema suele empezar después de escalar horizontalmente un servicio (más réplicas, más conexiones).

## Diagnóstico

1. **Contar conexiones por origen.** Con un usuario de administración:
   `SELECT usename, application_name, state, count(*) FROM pg_stat_activity GROUP BY 1, 2, 3 ORDER BY 4 DESC;`
2. **Buscar conexiones ociosas.** Muchas conexiones en estado `idle` indican pools sobredimensionados; muchas en
   `idle in transaction` indican transacciones que la aplicación no cierra.
3. **Comparar con el límite.** `SHOW max_connections;` muestra el máximo configurado. La suma de los pools de todas las
   réplicas de todos los servicios no debe superarlo.

## Mitigación

- Reducir el tamaño máximo del pool en cada réplica: con 10 réplicas y un pool de 20, el servicio puede abrir 200
  conexiones.
- Terminar sesiones `idle in transaction` antiguas con `pg_terminate_backend(pid)`, después de identificar a qué
  servicio pertenecen.
- Configurar `idle_in_transaction_session_timeout` para que el servidor cierre esas sesiones automáticamente.

## Solución estructural: PgBouncer

Un pooler como PgBouncer en modo `transaction` permite que cientos de conexiones de clientes compartan unas pocas
conexiones reales al servidor. Tener en cuenta que el modo `transaction` no admite características que dependen de la
sesión, como *prepared statements* del lado del servidor sin configuración adicional o `SET` de sesión.

## Qué no hacer

- No subir `max_connections` como primera respuesta: cada conexión consume memoria del servidor y el problema vuelve con
  el siguiente escalado.
- No reiniciar la base de datos en producción para liberar conexiones sin un incidente abierto.

## Escalamiento

Política interna de ejemplo: si el uso supera el 90 % de `max_connections` durante más de 5 minutos, abrir un incidente
SEV2 y avisar al equipo de bases de datos.
