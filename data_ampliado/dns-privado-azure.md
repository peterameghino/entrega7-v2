# Runbook: resolución de endpoints privados de Azure

Categoría: redes

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- `nslookup <cuenta>.blob.core.windows.net` desde un pod devuelve una dirección IP pública en lugar de una `10.x.x.x`.
- El recurso responde `403` con `ForbiddenByFirewall` o `PublicNetworkAccessDisabled` aunque la identidad tenga los
  roles correctos: el tráfico está saliendo por internet.
- Funciona desde un clúster y falla desde otro, con la misma imagen y la misma configuración.

## Diferencia con una falla de CoreDNS

Con una falla de CoreDNS el nombre no resuelve (`SERVFAIL`, `i/o timeout`) y se ven afectados varios nombres. Aquí el
nombre resuelve sin error, pero a la dirección equivocada, y solo para los recursos con endpoint privado.

## Diagnóstico

1. **Seguir la cadena de CNAME.** Debe pasar por la zona `privatelink.<servicio>.core.windows.net`. Si la respuesta
   incluye `privatelink` y termina en una IP pública, la zona privada no está vinculada a la red virtual del clúster.
2. **Ver los vínculos de la zona.** `az network private-dns link vnet list --zone-name <zona> --resource-group <rg>`.
3. **Ver el registro A.** `az network private-dns record-set a list --zone-name <zona> --resource-group <rg>`. Si falta,
   el endpoint privado se creó sin `private-dns-zone-group`.
4. **Ver el servidor DNS de la red.** Si la red virtual usa servidores DNS propios, estos deben reenviar la consulta a
   `168.63.129.16`, la dirección virtual de Azure. Un DNS local no ve las zonas privadas por sí solo.

## Acciones

- Vincular la zona a la red: `az network private-dns link vnet create --registration-enabled false ...`. El registro
  automático no corresponde en zonas `privatelink`.
- Crear el grupo de zonas con `az network private-endpoint dns-zone-group create`, para que el registro A se mantenga
  solo.
- Con DNS propio, agregar un reenviador condicional por cada zona pública del servicio (no por la zona `privatelink`).
- Esperar el vencimiento del TTL (10 segundos en los registros privados) y vaciar la caché de CoreDNS reiniciando el
  Deployment por tandas.

## Qué no hacer

- No fijar la IP en `/etc/hosts` ni en `hostAliases`: cambia si se recrea el endpoint.
- No habilitar el acceso público del recurso como mitigación.
- No crear dos zonas privadas con el mismo nombre vinculadas a la misma red: solo se admite una.

## Escalamiento

Si afecta a más de un servicio en producción, incidente SEV2 para el equipo de redes.
