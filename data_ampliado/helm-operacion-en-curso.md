# Runbook: release de Helm bloqueada

Categoría: despliegue

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- `Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress`.
- `helm list -a -n <namespace>` muestra la release en `pending-upgrade`, `pending-install` o `pending-rollback`.
- El pipeline de despliegue se canceló o su agente se reinició en medio de un `helm upgrade`.

## Qué es este bloqueo

Helm guarda cada revisión en un Secret llamado `sh.helm.release.v1.<release>.v<n>` en el namespace de la release. Una
revisión `pending-*` actúa como bloqueo. No tiene relación con el bloqueo del estado de Terraform: no hay lease ni
`LOCK_ID`, y `force-unlock` no existe en Helm.

## Diagnóstico

1. Confirmar que no haya otro despliegue corriendo: revisar el pipeline y el canal del equipo.
2. `helm history <release> -n <namespace>` muestra la última revisión con estado `deployed` y la revisión pendiente.
3. `kubectl get secrets -n <namespace> -l owner=helm,name=<release>` muestra los Secrets de las revisiones.

## Liberar la release

1. **Si existe una revisión `deployed`:** `helm rollback <release> <revision-deployed> -n <namespace> --wait`. Esto
   reemplaza el estado pendiente por una revisión nueva y sana.
2. **Si es la primera instalación (`pending-install`, sin revisión `deployed`):** `helm uninstall <release> -n
   <namespace>` y volver a instalar. Revisar antes que los PersistentVolumeClaim tengan la anotación
   `helm.sh/resource-policy: keep`.
3. **Último recurso:** borrar únicamente el Secret de la revisión pendiente, con una copia previa en un archivo local.
   Nunca borrar el Secret de la revisión `deployed`.

## Prevención

- Ejecutar los despliegues con `--atomic --timeout 10m`: ante un fallo, Helm vuelve solo a la revisión anterior.
- Definir en el pipeline un grupo de concurrencia por release, sin cancelación de la ejecución en curso.
- Limitar el historial con `--history-max 10`.

## Qué no hacer

- No usar `helm upgrade --force`: recrea recursos y puede cortar el servicio.
- No editar a mano el contenido del Secret de una revisión.

## Escalamiento

Si la release bloqueada impide revertir una versión defectuosa en producción, abrir un incidente SEV2.
