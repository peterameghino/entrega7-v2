# Runbook: credencial vencida de un service principal

Categoría: seguridad

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- `AADSTS7000222: The provided client secret keys are expired` en pipelines o aplicaciones.
- `AADSTS7000215: Invalid client secret provided` cuando se configuró el identificador del secreto en lugar de su valor.
- `AADSTS700016: Application not found in the directory` cuando el tenant o el client id son incorrectos.
- `401 Unauthorized` repentino en una automatización que no cambió, sin despliegue previo.

## Distinguir de otros errores de acceso

El error ocurre al pedir el token, antes de llegar al recurso. Un `403` significa que el token se obtuvo y falta un rol
sobre el recurso: es otro procedimiento. Un error `x509` por vencimiento corresponde a un certificado del servidor, no
a la identidad de la aplicación.

## Diagnóstico

1. Listar las credenciales y sus fechas: `az ad app credential list --id <app-id> --query "[].{fin:endDateTime}"`.
   El comando muestra metadatos y fechas, nunca el valor del secreto.
2. Buscar en los registros de inicio de sesión de Entra ID, en la sección de service principals, el código de error y la
   dirección de origen. Así se detectan consumidores que nadie recordaba.
3. Confirmar dónde se guarda el secreto: debe existir una única copia en Key Vault, referenciada por los consumidores.

## Renovación sin corte

1. Agregar una credencial nueva sin eliminar la anterior:
   `az ad app credential reset --id <app-id> --append --years 1`. Sin `--append` se borran todas las credenciales
   existentes y fallan los consumidores que todavía no se actualizaron.
2. Guardar el valor nuevo como una versión nueva del secreto en Key Vault.
3. Actualizar cada consumidor y comprobar en los registros que ya no se usa la credencial anterior.
4. Eliminar la credencial anterior recién después de 48 horas sin uso.

## Solución estructural

Reemplazar el secreto por federación de identidades (OIDC): el pipeline presenta un token firmado por su plataforma y no
hay ningún secreto que venza. El `subject` federado debe coincidir exactamente con el repositorio y la rama o el
entorno; si no coincide, la respuesta es `AADSTS70021`.

## Qué no hacer

- No enviar el secreto por chat ni pegarlo en el ticket.
- No crear un secreto sin vencimiento ni asignar `Owner` a la aplicación para probar si era un problema de permisos.

## Escalamiento

Si el despliegue a producción queda bloqueado, abrir un incidente SEV3; si la aplicación en producción no puede obtener
tokens, SEV1. Avisar al equipo de identidad en ambos casos.
