# Runbook: certificados TLS expirados

Categoría: seguridad

> Documento sintético con fines educativos. Los plazos son una política interna de ejemplo.

## Síntomas

- Clientes que fallan con `x509: certificate has expired or is not yet valid`, `CERT_HAS_EXPIRED` o
  `SSL certificate problem: certificate has expired`.
- Navegadores que muestran `NET::ERR_CERT_DATE_INVALID` para un dominio público.
- Errores repentinos entre microservicios con mTLS sin que haya habido un despliegue.

## Confirmar la expiración

1. Consultar el certificado que entrega el servidor:
   `openssl s_client -connect <host>:443 -servername <host> </dev/null | openssl x509 -noout -dates`.
   El campo `notAfter` indica la fecha de vencimiento.
2. Verificar también los certificados intermedios: una cadena incompleta produce errores parecidos
   (`unable to get local issuer certificate`) aunque el certificado final esté vigente.
3. Revisar el reloj del cliente: un reloj desfasado produce `certificate is not yet valid` con certificados correctos.

## Renovación con cert-manager

En los clústeres que usan cert-manager:

- `kubectl get certificate -A` lista los certificados y la columna `READY`. Un certificado con `READY=False` no se
  pudo renovar.
- `kubectl describe certificate <nombre> -n <namespace>` y `kubectl describe certificaterequest -n <namespace>` muestran
  el motivo, por ejemplo un desafío ACME `HTTP-01` que no responde porque el ingress no enruta `/.well-known/acme-challenge/`.
- Para forzar la renovación después de corregir la causa: `cmctl renew <nombre> -n <namespace>`.

## Mitigación urgente

Si el certificado ya expiró en un servicio crítico:

1. Abrir un incidente SEV2 (SEV1 si afecta el login o los pagos de clientes).
2. Emitir manualmente un certificado nuevo con la misma autoridad y cargarlo en el secreto TLS del ingress.
3. Reiniciar solo los componentes que no recargan el secreto automáticamente.

## Prevención

- Política interna de ejemplo: alertar cuando a un certificado le quedan menos de 21 días de vigencia y abrir un
  incidente SEV3 cuando le quedan menos de 7.
- No usar certificados emitidos a mano para servicios que pueden renovarse automáticamente.
- Mantener un inventario de certificados con su dueño y su fecha de vencimiento.
