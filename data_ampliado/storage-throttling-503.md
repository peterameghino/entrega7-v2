# Runbook: throttling de Azure Storage (HTTP 503 Server Busy)

Categoría: azure

> Documento sintético con fines educativos. Los límites son una política interna ficticia.

## Qué lo diferencia del throttling de Azure Resource Manager

Las operaciones de datos (leer un blob, escribir en una cola) no pasan por Azure Resource Manager. Cuando la cuenta o una
partición supera su capacidad, Azure Storage responde `503 Server Busy` con el código `ServerBusy`, o `500` con
`OperationTimedOut`. En cambio, las operaciones de administración de la cuenta (listar claves, cambiar la redundancia)
sí pasan por Resource Manager y reciben `429`.

## Síntomas

- Métrica `Transactions` con la dimensión `ResponseType` igual a `ServerBusyError` o `ClientThrottlingError`.
- `SuccessE2ELatency` muy superior a `SuccessServerLatency`: el tiempo se pierde en el cliente o en la red.
- Fallas concentradas en un prefijo de blobs mientras otros prefijos responden bien.

## Diagnóstico

1. **Cuenta o partición.** Si el error aparece en todos los contenedores, se alcanzó el límite de la cuenta. Si aparece
   en un único prefijo, hay una partición caliente.
2. **Patrón de nombres.** Los nombres que empiezan con una fecha u hora concentran las escrituras en una sola partición.
3. **Cantidad de solicitudes.** Muchos blobs chicos consumen la cuota de operaciones por segundo antes que el ancho de
   banda.

## Acciones

- Reintentar con espera exponencial: 3, 9 y 27 segundos, como máximo 3 reintentos, usando la política del SDK
  (`ExponentialRetry`). Esta respuesta normalmente no trae el header `Retry-After`.
- Anteponer al nombre del blob un hash de tres caracteres para repartir las escrituras entre particiones.
- Agrupar registros chicos en blobs de al menos 4 MiB.
- Mover la carga analítica a otra cuenta de almacenamiento, separada de la del tráfico transaccional.

## Qué no hacer

- No aplicar los tiempos de espera del runbook de Resource Manager: las cuotas y los códigos son distintos.
- No agregar una CDN delante de un contenedor con escrituras intensivas: solo alivia lecturas repetidas.
- No cambiar el nivel de acceso a `Archive` para reducir carga: los blobs dejan de ser legibles en línea.

## Escalamiento

Errores `ServerBusy` por encima del 1 % durante 10 minutos: incidente SEV3. Si afecta la carga de archivos de
clientes, SEV2 con aviso al equipo de plataforma de datos.
