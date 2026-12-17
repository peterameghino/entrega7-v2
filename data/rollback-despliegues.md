# Runbook: rollback de despliegues

Categoría: despliegue

> Documento sintético con fines educativos. Los criterios de decisión son una política interna de ejemplo.

## Cuándo hacer rollback

El rollback es la primera opción de mitigación cuando un incidente empieza poco después de un despliegue. Política
interna de ejemplo: si la tasa de errores o la latencia empeoran claramente en los 30 minutos posteriores a un
despliegue, se vuelve a la versión anterior antes de investigar la causa. Arreglar "hacia adelante" (un nuevo despliegue
con la corrección) solo se elige cuando el rollback no es posible.

## Rollback con kubectl

1. Ver el historial: `kubectl rollout history deployment/<nombre> -n <namespace>`.
2. Volver a la revisión anterior: `kubectl rollout undo deployment/<nombre> -n <namespace>`, o a una revisión concreta
   con `--to-revision=<n>`.
3. Seguir el avance: `kubectl rollout status deployment/<nombre> -n <namespace>`.

## Rollback con Helm

1. Ver las revisiones de la release: `helm history <release> -n <namespace>`.
2. Volver a una revisión: `helm rollback <release> <revision> -n <namespace> --wait`.
3. Helm crea una revisión nueva con el contenido de la anterior: el historial conserva el despliegue fallido para el
   análisis posterior.

## Cuándo el rollback no alcanza

- **Migraciones de base de datos.** Si la versión nueva aplicó una migración incompatible con la anterior, volver
  atrás el código puede romper la aplicación. Por eso las migraciones deben ser compatibles hacia atrás (expandir y
  luego contraer en despliegues separados).
- **Cambios de configuración externos.** Un cambio en secretos, DNS o infraestructura hecho junto con el despliegue no
  se revierte con `rollout undo`.
- **Feature flags.** Si la funcionalidad nueva está detrás de un feature flag, apagar el flag es más rápido y menos
  riesgoso que un rollback completo.

## Después del rollback

- Confirmar con métricas que el servicio volvió a los valores previos.
- Bloquear el pipeline para que no vuelva a desplegar la versión fallida automáticamente.
- Registrar la versión revertida y el motivo en el ticket del incidente para el postmortem.
