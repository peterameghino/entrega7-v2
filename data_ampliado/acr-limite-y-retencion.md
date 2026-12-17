# Runbook: Azure Container Registry saturado o sin la imagen

Categoría: kubernetes

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Síntomas

- Descargas lentas o `429 TOOMANYREQUESTS` del registro corporativo durante un escalado masivo.
- `manifest unknown` para una imagen que sí se desplegó hace semanas: la política de retención la eliminó.
- El push falla con `denied: the storage quota has been exceeded`.

## Retención y borrado

La tarea programada `acr purge` elimina los tags con más de 30 días. Un Deployment que no se actualizó en ese tiempo
sigue corriendo, porque la imagen está en el nodo, pero falla con `ImagePullBackOff` cuando el pod se mueve a un nodo
nuevo. No es un problema de permisos: `az aks check-acr` termina bien y el rol `AcrPull` está asignado.

Para evitarlo:

- Bloquear las imágenes desplegadas en producción:
  `az acr repository update --name <registro> --image <repo>:<tag> --write-enabled false --delete-enabled false`.
- Referenciar las imágenes por digest (`@sha256:...`) y excluir de la limpieza los digests en uso.
- Habilitar la eliminación temporal del registro con 7 días de retención, para poder restaurar un manifiesto.

## Recuperar una imagen eliminada

1. Con eliminación temporal activa: `az acr manifest list-deleted` y luego `az acr manifest restore`.
2. Sin ella, reconstruir desde el commit etiquetado. El digest resultante será distinto: actualizar el manifiesto del
   despliegue.

## Límite de descargas

El límite depende del SKU: Basic, Standard o Premium. Para un escalado masivo:

- Escalonar el escalado en tandas de 20 nodos.
- Reducir la cantidad y el tamaño de las capas: cada capa es una solicitud.
- Pasar a Premium y habilitar geo-replicación si los clústeres están en varias regiones.
- Habilitar el streaming de artefactos en los node pools, que arranca el contenedor sin descargar la imagen completa.

## Cuota de almacenamiento

`az acr show-usage --name <registro>` muestra el espacio usado. Ejecutar `acr purge --untagged` primero con
`--dry-run`: los manifiestos sin tag pueden ser plataformas de una imagen multi-arquitectura.

## Qué no hacer

- No volver a publicar un tag existente con otro contenido.
- No desactivar la retención por completo.

## Escalamiento

Si una imagen de producción no se puede recuperar ni reconstruir en 30 minutos, incidente SEV2.
