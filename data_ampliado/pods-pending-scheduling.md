# Runbook: pods en Pending sin nodo asignado

Categoría: kubernetes

> Documento sintético con fines educativos. Umbrales y plazos son una política interna ficticia.

## Cómo reconocerlo

Un pod en `Pending` todavía no tiene nodo, por lo que no hay contenedor, logs ni exit code. `kubectl logs` responde que
el contenedor está a la espera. Toda la información está en el evento `FailedScheduling` de `kubectl describe pod`, que
resume por qué se descartó cada nodo.

## Diagnóstico por mensaje

1. **`Insufficient cpu` o `Insufficient memory`.** El scheduler suma los `requests`, no el consumo. Un nodo con 20 % de
   uso real puede no tener lugar. Ver lo reservado en `Allocated resources` de `kubectl describe node <nodo>`.
2. **`node(s) had untolerated taint`.** Falta una toleration. Revisar si el taint es permanente (node pool dedicado) o una
   condición del nodo, como `node.kubernetes.io/disk-pressure` o `node.kubernetes.io/memory-pressure`.
3. **`node(s) didn't match Pod's node affinity/selector`.** La etiqueta pedida no existe en ningún nodo, muchas veces por
   haber recreado un node pool con otro nombre.
4. **`volume node affinity conflict`.** El disco está en una zona de disponibilidad y los nodos libres están en otra. Los
   discos zonales no se mueven: hace falta un nodo en la misma zona.
5. **`didn't match pod topology spread constraints`.** Con `whenUnsatisfiable: DoNotSchedule` y una zona sin nodos, el
   reparto exigido es imposible.
6. **`Too many pods`.** El nodo alcanzó `maxPods` (30 por defecto con Azure CNI clásico), aunque sobren CPU y memoria.

## Cluster autoscaler

Si el autoscaler está habilitado y no agrega nodos, leer su estado:
`kubectl describe configmap cluster-autoscaler-status -n kube-system`. Motivos habituales:

- El node pool ya llegó a `max-count`.
- Se agotó la cuota de vCPU de la suscripción: el evento muestra `QuotaExceeded` y hay que pedir un aumento.
- `SkuNotAvailable`: la región no tiene capacidad de ese tamaño de máquina. Usar un pool alternativo con otro SKU.
- El pod pide más recursos de los que tiene un nodo vacío del pool: ningún nodo nuevo serviría.

El evento `NotTriggerScaleUp` del pod indica cuál de estos motivos aplica. El autoscaler tarda entre 3 y 6 minutos en
entregar un nodo listo; no es una falla si el evento `TriggeredScaleUp` ya apareció.

## Acciones

- Ajustar los `requests` al percentil 95 del consumo observado en 14 días, con el Vertical Pod Autoscaler en modo
  `Off` (solo recomendaciones).
- Definir `PriorityClass` para los servicios críticos: pueden desalojar pods de menor prioridad.
- Mantener capacidad ociosa con pods de relleno de prioridad negativa, que se desalojan en cuanto llega un pod real.
- Crear las StorageClass con `volumeBindingMode: WaitForFirstConsumer`, para que el disco nazca en la zona del nodo
  elegido.

## Cuotas del namespace

Si el pod ni siquiera se crea, el problema no es el scheduler. El ReplicaSet registra `exceeded quota` cuando el
namespace superó su `ResourceQuota`, o `must specify limits.memory` cuando la cuota exige límites que el contenedor no
declara. Se diagnostica con `kubectl describe quota -n <namespace>` y `kubectl describe rs <replicaset>`.

La solución depende del caso: liberar recursos de trabajos viejos, pedir una ampliación al equipo de plataforma con la
justificación de consumo, o definir un `LimitRange` con valores por defecto para los contenedores que no los declaran. La
ampliación de cuota se aprueba en un plazo de 1 día hábil; durante un incidente SEV1 la aprueba la guardia de plataforma.

## PodDisruptionBudget y drenajes

Durante el mantenimiento de nodos, un pod puede quedar `Pending` porque el nodo de origen se drenó y el destino no tiene
lugar. En sentido inverso, `kubectl drain` se detiene con `Cannot evict pod as it would violate the pod's disruption
budget` cuando el presupuesto no permite interrupciones. Un PDB con `minAvailable` igual a la cantidad de réplicas
bloquea todo mantenimiento: usar `maxUnavailable: 1`.

Nunca borrar el PDB para completar un drenaje. Escalar el Deployment una réplica por encima de lo normal, esperar a que
esté lista y repetir el drenaje.

## Qué no hacer

- No eliminar los `requests` para que el pod entre: pasa a la clase `BestEffort` y es el primero en ser desalojado.
- No quitar taints de un nodo con una condición activa: el control plane los vuelve a poner.

## Escalamiento

Servicio crítico con menos del 50 % de sus réplicas asignadas durante 10 minutos: incidente SEV2, equipo de plataforma.
