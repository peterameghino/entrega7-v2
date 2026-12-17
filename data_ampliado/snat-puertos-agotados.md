# Runbook: puertos SNAT agotados

Categoría: redes

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- Timeouts intermitentes hacia destinos externos: `dial tcp <ip>:443: i/o timeout` o `context deadline exceeded`. El
  nombre resuelve bien; lo que falla es abrir la conexión.
- Las llamadas dentro del clúster y hacia endpoints privados no se ven afectadas.
- Empeora al escalar el servicio que hace las llamadas, y mejora solo unos minutos después de bajar el tráfico.

## Por qué ocurre

Cada conexión saliente a la misma IP y puerto de destino usa un puerto SNAT del balanceador. El Load Balancer reparte un
número fijo de puertos por nodo según el tamaño del node pool; al crecer el pool, cada nodo recibe menos. Un puerto
cerrado no se puede reutilizar de inmediato hacia el mismo destino.

## Diagnóstico

1. Métrica `SnatConnectionCount` con `ConnectionState = Failed` en el Load Balancer.
2. Comparar `UsedSnatPorts` con `AllocatedSnatPorts` por dirección IP de nodo: el agotamiento suele afectar a un solo
   nodo y no a todos.
3. Desde el nodo, `ss -tan state time-wait | wc -l` muestra cuántas conexiones cortas se están abriendo.

Descartar antes un problema de DNS (`nslookup` debe responder) y el throttling del proveedor (devuelve 429, no un
timeout).

## Acciones

- **Reutilizar conexiones.** Un cliente HTTP por proceso con keep-alive; crear un cliente por solicitud es la causa más
  frecuente.
- **Asignar más puertos.** `az aks update --load-balancer-outbound-ports 4000`, sumando IPs de salida administradas.
  Cada IP pública aporta 64 000 puertos para repartir entre todos los nodos.
- **Usar NAT Gateway** (`--outbound-type managedNATGateway`): asigna los puertos bajo demanda en lugar de repartirlos de
  antemano por nodo. Es la solución recomendada para más de 20 nodos.
- **Usar endpoints privados** para los servicios de Azure: ese tráfico no consume puertos SNAT.

## Qué no hacer

- No subir los timeouts del cliente: retiene los puertos por más tiempo.
- No agregar réplicas en los mismos nodos: compiten por los mismos puertos.
- No agregar reintentos inmediatos: cada intento abre otra conexión.

## Escalamiento

Si fallan los pagos u otra integración crítica con terceros, incidente SEV1; en los demás casos, SEV2 para el equipo de
redes.
