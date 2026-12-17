# Runbook: ImagePullBackOff en AKS

Categoría: kubernetes

> Documento sintético con fines educativos. Los nombres de registros y equipos son ejemplos ficticios.

## Síntomas

- Pods en estado `ErrImagePull` y luego `ImagePullBackOff`: el kubelet no pudo descargar la imagen y espera cada vez
  más antes de reintentar.
- En `kubectl describe pod` aparecen eventos como `Failed to pull image`, `manifest unknown`,
  `401 Unauthorized` o `no such host`.

## Diagnóstico por mensaje

1. **`manifest unknown` o `not found`.** El tag no existe en el registro. Verificar que el pipeline haya publicado la
   imagen y que el tag del manifiesto sea exactamente el mismo (un error típico es usar `latest` cuando el pipeline
   publica solo tags con el hash del commit).
2. **`401 Unauthorized` o `authentication required`.** El clúster no tiene permiso para leer el registro. En AKS con
   Azure Container Registry (ACR), la identidad del kubelet necesita el rol `AcrPull` sobre el registro.
3. **`no such host` o `i/o timeout`.** Problema de red o DNS entre el nodo y el registro: revisar reglas de firewall de
   salida, endpoints privados y la resolución DNS del nodo (ver el runbook de fallas de DNS).
4. **`toomanyrequests`.** El registro público aplicó un límite de descargas. Usar un registro propio como caché.

## Verificar la integración con ACR

- Ejecutar `az aks check-acr --name <cluster> --resource-group <rg> --acr <registro>.azurecr.io`: valida desde un nodo
  que la identidad del kubelet puede autenticarse y descargar.
- Si falla, asociar el registro con `az aks update --name <cluster> --resource-group <rg> --attach-acr <registro>`,
  que asigna el rol `AcrPull` a la identidad del kubelet.
- Para registros que no son ACR, crear un secreto de tipo `docker-registry` y referenciarlo en `imagePullSecrets` del
  pod o de la service account.

## Qué no hacer

- No usar credenciales de administrador del registro (`admin user`) en los clústeres: usar identidades administradas.
- No cambiar el tag a `latest` para salir del paso: rompe la trazabilidad entre el commit y lo desplegado.

## Prevención

- El pipeline debe verificar que la imagen exista en el registro antes de actualizar el manifiesto del despliegue.
- Política interna de ejemplo: las imágenes de producción se descargan solo desde el registro corporativo, nunca desde
  registros públicos.
