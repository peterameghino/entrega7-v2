# Runbook: fallas de resolución DNS en el clúster

Categoría: redes

> Documento sintético con fines educativos. Describe un clúster de ejemplo con CoreDNS.

## Síntomas

- Errores intermitentes como `dial tcp: lookup <servicio> on 10.0.0.10:53: i/o timeout`, `no such host` o respuestas
  `SERVFAIL`.
- Fallas que afectan a varios servicios a la vez, sin relación con un despliegue.
- Latencia alta en llamadas a dominios externos y no tanto en llamadas internas, o al revés.

## Diagnóstico

1. **Probar desde un pod de diagnóstico.** `kubectl run dns-test --rm -it --image=<imagen-con-dnsutils> -- sh` y luego
   `nslookup kubernetes.default.svc.cluster.local` y `nslookup <dominio-externo>`.
2. **Revisar CoreDNS.** `kubectl get pods -n kube-system -l k8s-app=kube-dns` muestra si las réplicas están listas, y
   `kubectl logs -n kube-system -l k8s-app=kube-dns` muestra errores de reenvío (`forward`) hacia los servidores DNS
   superiores.
3. **Revisar la carga.** Si CoreDNS tiene uso de CPU alto o reinicios, el clúster puede estar generando demasiadas
   consultas.

## El efecto de `ndots:5`

Por defecto, el `/etc/resolv.conf` de cada pod tiene `options ndots:5`. Un nombre con menos de cinco puntos, como
`api.proveedor.com`, se prueba primero con cada dominio de búsqueda del clúster (`<namespace>.svc.cluster.local`,
`svc.cluster.local`, `cluster.local`) antes de consultarse tal cual. Cada llamada externa puede generar varias
consultas fallidas y multiplicar la carga de CoreDNS.

Mitigaciones:

- Usar nombres totalmente calificados terminados en punto (`api.proveedor.com.`) en la configuración de los clientes.
- Bajar `ndots` a 2 en el `dnsConfig` de los pods que hacen muchas llamadas externas.

## Acciones

- Escalar CoreDNS (más réplicas) si está saturado.
- Habilitar NodeLocal DNSCache para que cada nodo tenga una caché DNS local y reducir la carga sobre CoreDNS.
- Si los errores son de reenvío, verificar la conectividad con los servidores DNS configurados en la red virtual.

## Escalamiento

Una falla de DNS del clúster afecta a todos los servicios: si la resolución interna falla para más de un servicio
crítico, abrir un incidente SEV1 y avisar al equipo de plataforma.
