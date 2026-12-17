# Runbook: bloqueo del estado de Terraform

Categoría: infraestructura

> Documento sintético con fines educativos. Describe un backend de ejemplo en Azure Storage.

## Síntoma

`terraform plan` o `terraform apply` termina con:

```
Error: Error acquiring the state lock
Lock Info:
  ID:        <LOCK_ID>
  Operation: OperationTypeApply
  Who:       <usuario>@<equipo>
```

Terraform bloquea el archivo de estado mientras una operación lo modifica, para que dos ejecuciones simultáneas no lo
corrompan. Con el backend `azurerm`, el bloqueo es un *lease* sobre el blob del estado en la cuenta de almacenamiento.

## Diagnóstico

1. **¿Hay otra ejecución en curso?** Revisar los pipelines de infraestructura y preguntar en el canal del equipo. Si
   otra ejecución está activa, esperar a que termine: el bloqueo está cumpliendo su función.
2. **¿La ejecución anterior se interrumpió?** Un agente de CI cancelado o una sesión cerrada en medio de un `apply`
   dejan el lease tomado. El campo `Who` y la hora del bloqueo ayudan a identificarla.
3. **Ver el estado del lease.** En el portal o con `az storage blob show`, el blob del estado muestra
   `lease state: leased` mientras está bloqueado.

## Liberar un bloqueo huérfano

Solo cuando se confirmó que ninguna ejecución está activa:

1. Ejecutar `terraform force-unlock <LOCK_ID>` desde el mismo directorio y con el mismo backend. El `LOCK_ID` es el que
   muestra el mensaje de error.
2. Antes de un nuevo `apply`, ejecutar `terraform plan` y revisar que no haya cambios inesperados: una ejecución
   interrumpida puede haber aplicado una parte de los recursos.
3. Registrar en el ticket quién liberó el bloqueo y por qué.

## Qué no hacer

- No borrar ni reemplazar el archivo de estado para "destrabar" la ejecución.
- No usar `-lock=false` en ejecuciones que modifican infraestructura.
- No romper el lease manualmente desde el portal mientras otra persona ejecuta un `apply`.

## Prevención

- Habilitar el versionado del contenedor del estado para poder recuperar una versión anterior.
- Configurar los pipelines para que no se ejecuten dos `apply` del mismo estado en paralelo (concurrencia 1).
- Política interna de ejemplo: un bloqueo de más de 2 horas sin ejecución asociada se trata como incidente SEV3.
