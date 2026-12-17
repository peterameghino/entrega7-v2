# Runbook: nodos con DiskPressure y pods desalojados

Categoría: kubernetes

> Documento sintético con fines educativos. Los umbrales citados son ejemplos; cada distribución de Kubernetes define
> los suyos.

## Síntomas

- `kubectl describe node <nodo>` muestra la condición `DiskPressure=True` y el taint
  `node.kubernetes.io/disk-pressure:NoSchedule`.
- Pods en estado `Evicted` con el mensaje `The node was low on resource: ephemeral-storage`.
- Pods nuevos que quedan en `Pending` porque el scheduler no los asigna al nodo afectado.

## Por qué ocurre

El kubelet vigila el espacio libre del sistema de archivos del nodo y del almacenamiento de imágenes. Cuando el espacio
libre baja del umbral de desalojo (por ejemplo, `nodefs.available<10%`), primero intenta borrar imágenes y contenedores
sin uso, y si no alcanza, desaloja pods empezando por los que más almacenamiento efímero consumen.

Causas frecuentes:

- Logs de aplicaciones escritos en el sistema de archivos del contenedor en lugar de stdout.
- Muchas imágenes grandes acumuladas por despliegues frecuentes.
- Volúmenes `emptyDir` sin `sizeLimit` usados como caché.

## Diagnóstico

1. Identificar los pods que más consumen: `kubectl get pods -A -o wide --field-selector spec.nodeName=<nodo>` y revisar
   el uso de `ephemeral-storage` en las métricas del nodo.
2. Desde una sesión de depuración en el nodo (`kubectl debug node/<nodo> -it --image=<imagen-de-diagnostico>`), revisar
   el uso con `du -sh /var/lib/containerd /var/log`.

## Acciones

- Borrar imágenes sin uso en el nodo con `crictl rmi --prune`.
- Corregir el workload que escribe en disco: enviar logs a stdout y definir `resources.limits.ephemeral-storage`.
- Hacer `kubectl drain` del nodo y reemplazarlo si el disco está dañado o el problema se repite.
- Los pods `Evicted` no se borran solos: limpiarlos con `kubectl delete pod --field-selector=status.phase=Failed -n
  <namespace>` después de corregir la causa.

## Prevención

- Política interna de ejemplo: todos los contenedores declaran `requests` y `limits` de `ephemeral-storage`, y los
  `emptyDir` tienen `sizeLimit`.
- Alertar cuando un nodo supera el 80 % de uso de disco, antes de llegar al umbral de desalojo.
