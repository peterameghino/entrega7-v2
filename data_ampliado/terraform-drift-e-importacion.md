# Runbook: drift, importación y recuperación del estado de Terraform

Categoría: infraestructura

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Qué es el drift

Hay drift cuando un recurso real cambió fuera de Terraform (portal, CLI, otra automatización). No es un bloqueo del
estado: `terraform plan` termina bien, pero propone cambios que nadie pidió. Un `apply` a ciegas revertiría el cambio
manual, que quizá fue la mitigación de un incidente.

## Detectar el drift

1. `terraform plan -refresh-only -detailed-exitcode`. Código 0: sin diferencias. Código 2: hay drift. Código 1: error.
2. El pipeline nocturno ejecuta ese comando en cada entorno y abre un ticket si el código es 2.
3. Buscar en el Activity Log quién hizo el cambio y por qué, antes de decidir.

## Resolver el drift

- **El cambio manual es correcto:** llevarlo al código y ejecutar `terraform apply -refresh-only` para actualizar solo
  el estado.
- **El cambio manual es incorrecto:** aplicar el código con un `apply` normal, con el plan revisado por otra persona.
- **El atributo lo administra otro sistema** (por ejemplo, la cantidad de nodos la cambia el autoscaler): declararlo en
  `lifecycle { ignore_changes = [node_count] }`.

Plazo de la política interna: todo drift en producción se resuelve en 2 días hábiles.

## Importar un recurso existente

1. Escribir un bloque `import { to = ... id = "..." }` junto con el recurso. Desde la versión 1.5 es preferible al comando
   `terraform import`, porque la importación queda revisada en el plan.
2. Generar un borrador con `terraform plan -generate-config-out=generado.tf` y limpiarlo: incluye atributos calculados.
3. Aplicar solo cuando el plan muestre `1 to import, 0 to add, 0 to change, 0 to destroy`.

## Mover o renombrar sin recrear

Usar bloques `moved { from = ... to = ... }`. Sin ellos, cambiar el nombre de un recurso se interpreta como destruir uno y
crear otro. Para quitar un recurso del estado sin destruirlo, usar un bloque `removed` con
`lifecycle { destroy = false }`.

## El plan propone destruir una base de datos

Detener el pipeline. Buscar en el plan la línea `forces replacement`, que señala el atributo inmutable que cambió. Los
recursos con datos llevan `prevent_destroy = true` y un bloqueo `CanNotDelete` en Azure. Ese bloqueo protege el recurso
real y no tiene relación con el bloqueo del archivo de estado.

## Recuperar un estado dañado o perdido

1. **Detener todos los pipelines** de ese entorno: un `apply` contra un estado vacío crearía recursos duplicados.
2. **Listar las versiones del blob** del estado: `az storage blob list --include v --container-name <contenedor>`. El
   contenedor tiene el versionado habilitado y eliminación temporal de 30 días.
3. **Descargar la versión anterior** y verificar los campos `lineage` y `serial`. El `lineage` debe coincidir con el del
   entorno; si no coincide, ese archivo pertenece a otro estado.
4. **Restaurar con `terraform state push`.** Si el `serial` del archivo es menor que el actual, Terraform rechaza la
   subida: incrementar el `serial` en la copia local. No usar `-force`, porque también omite la verificación de
   `lineage`.
5. **Validar con `terraform plan`.** Debe mostrar solo los cambios hechos después de la versión restaurada. Esos recursos
   se importan, no se recrean.

Si no existe ninguna versión anterior, reconstruir el estado con bloques `import`, empezando por la red y los recursos con
datos.

## Versiones de providers

Un error `Inconsistent dependency lock file` no es un bloqueo del estado: el archivo `.terraform.lock.hcl` no coincide con
las versiones pedidas. Se actualiza con `terraform init -upgrade` en una rama, se agregan los hashes de las plataformas de
CI con `terraform providers lock -platform=linux_amd64` y se revisa el diff.

Un error `state snapshot was created by Terraform vX, which is newer than current` indica que alguien aplicó con una
versión más nueva: alinear la versión del pipeline, nunca editar el campo `terraform_version` del estado.

## Secretos en el estado

El estado guarda en texto plano los valores de todos los atributos, incluidos los marcados `sensitive`. El acceso al
contenedor se limita a la identidad del pipeline y al equipo de plataforma. Si un estado se expuso, rotar todos los
secretos que contiene y abrir un incidente SEV1.

## Qué no hacer

- No editar el JSON del estado a mano, salvo el `serial` de una copia durante una recuperación.
- No usar `-target` de forma habitual: deja el resto de la configuración sin verificar.
- No ejecutar `terraform state rm` para silenciar un error de permisos.

## Escalamiento

Estado perdido en producción: SEV2. Destrucción accidental de un recurso con datos: SEV1.
