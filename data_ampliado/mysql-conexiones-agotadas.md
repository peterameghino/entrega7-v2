# Runbook: conexiones agotadas en MySQL

Categoría: bases-de-datos

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- Las aplicaciones fallan con `ERROR 1040 (HY000): Too many connections`.
- Una cuenta puntual falla con `ERROR 1226 (42000): User has exceeded the max_user_connections resource` mientras las
  demás siguen conectándose con normalidad.
- El contador `Aborted_connects` crece aunque el tráfico de usuarios no haya cambiado.

## Diagnóstico

1. **Usar la conexión reservada.** MySQL conserva una conexión adicional para una cuenta con el privilegio
   `CONNECTION_ADMIN`: entrar con esa cuenta aunque las aplicaciones no puedan conectarse.
2. **Ver quién ocupa las conexiones.** `SHOW FULL PROCESSLIST;` muestra usuario, host, comando y tiempo. Muchas filas
   `Sleep` con tiempos altos indican conexiones que el pool de la aplicación no devuelve.
3. **Comparar el máximo histórico con el límite.** `SHOW GLOBAL STATUS LIKE 'Max_used_connections';` contra
   `SHOW VARIABLES LIKE 'max_connections';`.
4. **Revisar hilos activos.** `Threads_connected` alto con `Threads_running` bajo es un problema de pools ociosos; los
   dos altos a la vez indican consultas lentas que retienen conexiones.

## Mitigación

- Bajar el tiempo de vida de las conexiones ociosas: `SET GLOBAL wait_timeout = 120;`. El valor afecta solo a las
  sesiones nuevas.
- Terminar sesiones `Sleep` antiguas con `KILL <id>`, después de confirmar el servicio dueño.
- Si la causa es una sola cuenta, limitarla con `ALTER USER ... WITH MAX_USER_CONNECTIONS 50`.

## Solución estructural: ProxySQL

ProxySQL multiplexa las conexiones de muchas aplicaciones sobre un conjunto chico de conexiones al servidor. El
multiplexado se desactiva para una sesión que usa variables de usuario, tablas temporales o `GET_LOCK()`, así que esas
sesiones retienen una conexión real hasta terminar.

## Qué no hacer

- No reiniciar `mysqld` para liberar conexiones: se pierde el buffer pool y la recuperación en frío es más lenta.
- No subir `max_connections` sin revisar `open_files_limit` y la memoria por sesión.

## Escalamiento

Si más del 85 % de las conexiones está en uso durante 10 minutos, abrir un incidente SEV2 y avisar al equipo de datos.
