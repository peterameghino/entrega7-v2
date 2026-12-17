# Runbook: throttling de Azure Key Vault

Categoría: seguridad

> Documento sintético con fines educativos. Los límites son una política interna ficticia.

## Síntomas

- `429 Too Many Requests` al leer secretos, con el mensaje `Request was not processed because too many requests were
  received`. La identidad tiene permisos correctos: el mismo secreto se lee bien unos segundos después.
- Arranques lentos de muchos pods a la vez después de un reinicio masivo o de un escalado automático.
- Métrica `ServiceApiResult` del vault con el código 429.

## Por qué no es un problema de permisos

Un acceso denegado produce `403` con `ForbiddenByRbac` o `ForbiddenByFirewall`, y falla siempre. El throttling produce
`429` y es intermitente. Asignar más roles no cambia nada. Tampoco es la cuota de Azure Resource Manager: leer un
secreto es una operación del plano de datos del vault y tiene su propio límite por vault y por región.

## Diagnóstico

1. **Contar operaciones por cliente.** En los registros `AuditEvent`, agrupar por `clientInfo_s` e
   `identity_claim_appid_g` para encontrar la aplicación que más lee.
2. **Distinguir operaciones.** `SecretGet` es barata; crear o firmar con claves RSA de 4096 bits en HSM consume mucho más
   presupuesto.
3. **Buscar lecturas por solicitud.** El error típico es leer el secreto en cada solicitud HTTP en lugar de hacerlo una
   vez al arrancar.

## Acciones

- Cachear los secretos en memoria durante 8 horas y refrescarlos en segundo plano con una variación aleatoria.
- Espera exponencial con las pausas 1, 2, 4, 8 y 16 segundos ante un 429.
- En AKS, subir el intervalo `rotationPollInterval` del Secrets Store CSI Driver de 2 minutos a 30 minutos.
- Separar en vaults distintos los secretos de aplicaciones con mucho tráfico: el límite es por vault.

## Rotación con caché

Con caché, un secreto rotado tarda en llegar a las aplicaciones. Mantener válidas la versión anterior y la nueva durante
al menos 24 horas, y recién después deshabilitar la anterior.

## Qué no hacer

- No copiar el secreto a un ConfigMap para evitar la lectura.
- No reiniciar todos los pods a la vez: multiplica las lecturas y prolonga el throttling.

## Escalamiento

Si los 429 impiden el arranque de un servicio crítico durante más de 10 minutos, abrir un incidente SEV2.
