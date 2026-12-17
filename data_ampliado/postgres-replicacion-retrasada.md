# Runbook: retraso de replicación en PostgreSQL

Categoría: bases-de-datos

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- Las lecturas en la réplica devuelven datos viejos: un pedido recién creado no aparece al consultarlo.
- El disco del primario se llena con archivos en `pg_wal`, sin que crezcan las tablas.
- Consultas en la réplica canceladas con `canceling statement due to conflict with recovery`.

## Diagnóstico

1. **Medir el retraso desde el primario.** `SELECT application_name, state, replay_lag,
   pg_wal_lsn_diff(sent_lsn, replay_lsn) FROM pg_stat_replication;`. Si la réplica no aparece en la vista, está
   desconectada, no retrasada.
2. **Medir el retraso desde la réplica.** `SELECT now() - pg_last_xact_replay_timestamp();`. En una base sin escrituras
   el valor crece aunque no haya retraso real: contrastarlo con la medición del primario.
3. **Buscar slots abandonados.** `SELECT slot_name, active, wal_status FROM pg_replication_slots;`. Un slot con
   `active = false` obliga al primario a conservar WAL indefinidamente y termina llenando el disco.

## Acciones según la causa

- **Slot inactivo de una réplica eliminada:** borrarlo con `pg_drop_replication_slot('<nombre>')` después de confirmar
  que ningún consumidor lo necesita. Definir `max_slot_wal_keep_size` para acotar el WAL retenido.
- **Consulta larga en la réplica:** el replay espera hasta `max_standby_streaming_delay` y luego cancela la consulta.
  Mover los reportes pesados a una réplica dedicada.
- **Red o disco de la réplica saturados:** comparar `write_lag`, `flush_lag` y `replay_lag`. Si solo `replay_lag` es
  alto, el cuello de botella es la aplicación de cambios, no la red.

## Mitigación

Si el retraso supera los 30 segundos, sacar la réplica del balanceador de lecturas y enviar ese tráfico al primario,
siempre que su CPU esté por debajo del 60 %. Las operaciones que leen lo que acaban de escribir van siempre al primario.

## Qué no hacer

- No promover una réplica retrasada: se pierden las transacciones confirmadas que todavía no recibió.
- No borrar archivos de `pg_wal` a mano: corrompe el clúster de base de datos.
- No activar `hot_standby_feedback` sin medir el crecimiento de las tablas en el primario.

## Escalamiento

Retraso mayor a 5 minutos, o disco de WAL por encima del 80 %: incidente SEV2. Si el primario se queda sin disco, SEV1.
