# Runbook: acceso denegado a Azure Key Vault

Categoría: seguridad

> Documento sintético con fines educativos. Los nombres de roles corresponden al modelo RBAC de Azure; los plazos son
> una política interna de ejemplo.

## Síntomas

- Aplicaciones que no arrancan porque no pueden leer un secreto, con errores `403 Forbidden` y el código
  `ForbiddenByRbac` o `AccessDenied`.
- Mensajes como `Caller is not authorized to perform action on resource` al ejecutar
  `az keyvault secret show`.
- Errores `SecretNotFound` cuando el secreto fue eliminado o se pide una versión que no existe.

## Diagnóstico

1. **Identificar quién llama.** El mensaje de error incluye el `oid` (object id) de la identidad. En AKS suele ser la
   identidad administrada asociada al workload (workload identity) y no la del clúster.
2. **Ver el modelo de permisos del vault.** Un Key Vault usa RBAC de Azure o políticas de acceso (access policies),
   no ambos. Con RBAC, una política de acceso no tiene efecto, y viceversa.
3. **Revisar las asignaciones de rol.** Para leer secretos, la identidad necesita el rol `Key Vault Secrets User` sobre
   el vault (o sobre el secreto). `Reader` no alcanza: solo permite ver metadatos del recurso, no el valor del secreto.
4. **Revisar la red.** Con el firewall del vault habilitado, las llamadas desde redes no permitidas fallan con
   `ForbiddenByFirewall`, que no se resuelve con roles.

## Acciones

- Asignar el rol mínimo necesario a la identidad correcta:
  `az role assignment create --role "Key Vault Secrets User" --assignee <object-id> --scope <id-del-vault>`.
- Las asignaciones de rol pueden tardar algunos minutos en propagarse: reintentar con espera antes de escalar.
- Si el secreto fue eliminado por error y el vault tiene *soft delete*, recuperarlo con `az keyvault secret recover`.

## Qué no hacer

- No asignar `Key Vault Administrator` ni `Owner` para resolver un problema de lectura.
- No copiar el valor del secreto en variables de entorno del pipeline como solución temporal.

## Prevención

- Política interna de ejemplo: cada aplicación usa su propia identidad administrada, con acceso solo a sus secretos.
- Rotar los secretos con fecha de expiración y alertar 14 días antes del vencimiento.
