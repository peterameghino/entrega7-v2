"""Controles de respaldo: regresión con la respuesta defectuosa real y casos límite de comandos, hechos y estructura."""

import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.grounding import normalizar, verificar_respuesta
from agent.respaldo import (
    comando_respaldado,
    desde_primera_seccion,
    extraer_comandos,
    podar,
    problemas_de_citas_literales,
    problemas_de_comandos,
    problemas_de_estructura,
)
from agent.schemas import ResultadoHerramienta
from agent.tools import cargar_incidentes
from rag.documents import DATA_DIR
from rag.store import Fragmento

INCIDENTES = cargar_incidentes()
KV, READY = "keyvault-acceso-denegado.md", "aks-readiness-probe.md"
TEXTOS = {d: (DATA_DIR / d).read_text(encoding="utf-8") for d in (KV, READY)}
FUENTES = list(TEXTOS.values())
VALORES = (" ".join(FUENTES) + " checkout-api config-sync produccion").casefold()

# Extracto literal de la respuesta real de la primera ejecución (2026-12-01): citas válidas, contenido sin respaldo.
DEFECTUOSA = """Perfecto. Ahora tengo toda la información. Aquí está el análisis completo:

## **Diagnóstico**

El vault fue migrado al modelo **RBAC**, pero la identidad administrada de `config-sync` fue rebajada al rol `Reader`
[INC-1038], que solo permite ver metadatos del recurso [aks-readiness-probe.md#0].

## **Pasos recomendados**

**1. Esperar a que `config-sync` arranque**
```
kubectl get pod -n <namespace> -l app=config-sync -w
```
```
kubectl logs -l app=config-sync -n <namespace> --since=5m
```

**2. Validar** [keyvault-acceso-denegado.md#0]

## **Limitaciones**

- Ninguna.
"""
VALIDA = """## Hechos
- «az keyvault secret show: 403 Forbidden, code ForbiddenByRbac» [INC-1038]
- Evidencia: «tiene solo el rol Reader sobre el vault kv-checkout-demo» [INC-1038]
## Hipótesis
- Probablemente a la identidad le falta un rol de lectura de secretos. [INC-1038] [keyvault-acceso-denegado.md#0]
## Pasos
1. Asignar el rol mínimo [keyvault-acceso-denegado.md#0]:
   ```bash
   az role assignment create --role "Key Vault Secrets User" \\
     --assignee <object-id> --scope <id-del-vault>
   ```
2. Revisar `kubectl get pods -n <namespace> -l app=checkout-api` [aks-readiness-probe.md#0]
## Limitaciones
- No se sabe quién hizo el cambio.
"""


def hilo(respuesta: str) -> list:
    r = [
        ResultadoHerramienta(
            herramienta="obtener_incidente", estado="ok", mensaje="m", incidente=INCIDENTES[i]
        ).model_dump_json()
        for i in ("INC-1042", "INC-1038")
    ]
    fragmentos = [Fragmento(id=f"{d}#0", documento=d, fragmento=0, texto=t, similitud=0.5) for d, t in TEXTOS.items()]
    r.append(
        ResultadoHerramienta(
            herramienta="buscar_runbooks", estado="ok", mensaje="m", fragmentos=fragmentos
        ).model_dump_json()
    )
    previos = [ToolMessage(x, tool_call_id=str(i)) for i, x in enumerate(r)]
    return [HumanMessage("Investigá INC-1042"), *previos, AIMessage(respuesta)]


def test_the_real_defective_answer_is_rejected():
    problema, resultado = verificar_respuesta(hilo(DEFECTUOSA))
    assert problema and resultado.tipo == "abstencion"
    assert "kubectl get pod -n <namespace> -l app=config-sync -w" in problema
    assert "kubectl logs -l app=config-sync" in problema
    assert "faltan secciones (hechos, hipotesis)" in problema


@pytest.mark.parametrize(
    "inventado",
    [
        "- «La identidad administrada de config-sync fue rebajada al rol Reader» [INC-1038]",
        "- La identidad administrada de config-sync fue rebajada al rol Reader [INC-1038]",
        "- El vault kv-checkout-demo pasó de access policies a RBAC en 2026 [INC-1038]",  # fecha y texto alterados
    ],
)
def test_the_invented_role_change_never_reaches_the_user_as_a_fact(inventado):
    mensajes = hilo(VALIDA.replace("## Hipótesis", f"{inventado}\n## Hipótesis"))
    problema, resultado = verificar_respuesta(mensajes)
    final = normalizar(mensajes)
    assert problema is None and resultado.tipo == "fundamentada"
    assert inventado not in final and "Se omitieron 1 elemento(s)" in final


def test_literal_facts_without_quotes_are_accepted():
    """Así los escribió el modelo real: copiados palabra por palabra, pero sin comillas."""
    linea = (
        "- La identidad administrada de config-sync tiene solo el rol Reader sobre el vault kv-checkout-demo [INC-1038]"
    )
    mensajes = hilo(VALIDA.replace("## Hipótesis", f"{linea}\n## Hipótesis"))
    assert verificar_respuesta(mensajes)[0] is None and linea in normalizar(mensajes)


def test_real_draft_with_an_uncited_step_keeps_only_what_is_supported():
    """Pasos del borrador real de la segunda ejecución: el 4 es una conclusión propia, sin runbook."""
    paso = "3. Una vez config-sync esté disponible, el Ingress resolverá los 503. [INC-1042]"
    mensajes = hilo(VALIDA.replace("## Limitaciones", f"{paso}\n## Limitaciones"))
    problema, resultado = verificar_respuesta(mensajes)
    assert problema is None and resultado.tipo == "fundamentada"
    assert paso not in normalizar(mensajes) and "az role assignment create" in normalizar(mensajes)


def test_a_valid_report_is_accepted_and_the_preamble_is_dropped():
    problema, resultado = verificar_respuesta(hilo(VALIDA))
    assert problema is None and resultado.tipo == "fundamentada"
    assert resultado.fuentes == [f"{KV}#0", f"{READY}#0"] and resultado.incidentes == ["INC-1038"]
    assert normalizar(hilo("Perfecto, acá va: Reader fue rebajado.\n\n" + VALIDA)) == VALIDA.rstrip("\n")


@pytest.mark.parametrize(
    ("viejo", "nuevo", "esperado"),
    [
        ("## Hipótesis\n", "", "faltan secciones"),
        ("## Pasos\n", "", "faltan secciones"),
        ("[INC-1038]", "", "debe ser una cita"),  # ningún hecho ni hipótesis queda respaldado
        ("«", "«Inventado: ", "no es literal"),
    ],
)
def test_a_report_left_without_a_section_is_rejected(viejo, nuevo, esperado):
    texto = VALIDA.replace(viejo, nuevo)
    if viejo == "[INC-1038]":
        texto = texto.replace("[keyvault-acceso-denegado.md#0]\n## Pasos", "\n## Pasos")
    problema, resultado = verificar_respuesta(hilo(texto))
    assert problema and esperado in problema and resultado.tipo == "abstencion"


@pytest.mark.parametrize(
    ("viejo", "nuevo", "prohibido"),
    [
        ("## Limitaciones", "## Conclusión\nFue un error humano.\n## Limitaciones", "error humano"),
        ("[INC-1038]\n- Evidencia", "[INC-1042]\n- Evidencia", "ForbiddenByRbac» [INC-1042]"),
        ("[INC-1038]\n- Evidencia", "\n- Evidencia", "ForbiddenByRbac»"),
        ("- Evidencia: ", "- La identidad perdió permisos de lectura de secretos y por eso ", "perdió permisos"),
        ("«tiene solo el rol Reader sobre el vault kv-checkout-demo»", "«Reader»", "«Reader»"),
        (" [aks-readiness-probe.md#0]\n## Lim", "\n## Lim", "kubectl get pods"),
        ("--assignee <object-id>", "--assignee <object-id> --yes", "--yes"),
        ("«az keyvault secret show: 403 Forbidden", "«az keyvault secret show: 401 Forbidden", "401"),
        ("- No se sabe", "- Probar `kubectl delete pod x`. No se sabe", "delete pod"),
    ],
)
def test_unsupported_elements_are_removed_and_the_removal_is_declared(viejo, nuevo, prohibido):
    assert viejo in VALIDA
    mensajes = hilo(VALIDA.replace(viejo, nuevo, 1))
    problema, resultado = verificar_respuesta(mensajes)
    final = normalizar(mensajes)
    assert problema is None and resultado.tipo == "fundamentada"
    assert prohibido not in final and "Se omitieron 1 elemento(s)" in final


def test_pruning_is_stable_and_never_adds_claims():
    sucia = VALIDA.replace("2. Revisar", "2. Ejecutar `kubectl delete pod x` [aks-readiness-probe.md#0]\n3. Revisar")
    una = normalizar(hilo(sucia))
    assert normalizar(hilo(una)) == una
    originales = {x.strip() for x in sucia.splitlines()}
    assert [x for x in una.splitlines() if x.strip() and x.strip() not in originales] == [
        "- Se omitieron 1 elemento(s) de la respuesta del modelo que no tenían respaldo en la evidencia."
    ]


@pytest.mark.parametrize("titulo", ["## Hechos", "### **Hechos**", "**Hechos**", "**Hechos:**", "## 1. Hechos"])
def test_heading_styles_are_tolerated(titulo):
    assert problemas_de_estructura(VALIDA.replace("## Hechos", titulo), INCIDENTES) == []


@pytest.mark.parametrize(
    "comando",
    [
        "kubectl get pods -n <namespace> -l app=<app> -o wide",
        "kubectl get pods -n <ns> -l app=checkout-api",
        "kubectl get pods",
        "kubectl describe pod <pod> -n <namespace>",
        "kubectl logs <pod> -n <namespace> --since=15m",
        "kubectl rollout undo deployment/checkout-api -n <namespace>",
        "kubectl rollout status",
        "az role assignment create --assignee <object-id> --role 'Key Vault Secrets User' --scope <vault>",
        "az keyvault secret show",
    ],
)
def test_supported_commands_are_accepted(comando):
    assert comando_respaldado(comando, FUENTES, VALORES)


@pytest.mark.parametrize(
    "comando",
    [
        "kubectl get pod -n <namespace> -l app=config-sync -w",
        "kubectl logs -l app=config-sync -n <namespace> --since=5m",
        "kubectl logs <pod> -n <namespace> --since=5m",
        "kubectl delete pod <pod> -n <namespace>",
        "kubectl rollout restart deployment/checkout-api",
        "kubectl rollout undo deployment/inventado-api -n <namespace>",
        "kubectl describe pod checkout -n <namespace>",
        "kubectl get pods -N <namespace>",
        "az role assignment create --role Owner --assignee <object-id> --scope <id>",
        "az role assignment delete --assignee <object-id>",
        "az keyvault secret sho",
        "helm rollback release 3",
        "rm -rf /var/lib",
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity",
    ],
)
def test_unsupported_commands_are_rejected(comando):
    assert not comando_respaldado(comando, FUENTES, VALORES)
    assert problemas_de_comandos(f"Ejecutar `{comando}`", FUENTES, VALORES)
    assert problemas_de_comandos(f"```bash\n{comando}\n```", FUENTES, VALORES)


def test_every_runbook_command_supports_itself():
    for ruta in sorted(Path(DATA_DIR).glob("*.md")):
        texto = ruta.read_text(encoding="utf-8")
        for comando in extraer_comandos(texto):
            assert comando_respaldado(comando, [texto], ""), (ruta.name, comando)


def test_command_extraction_handles_blocks_pipes_continuations_and_prose():
    texto = "```bash\n# nota\n$ kubectl get pods \\\n  -n x | curl http://x && az login\n```\n`kubectl` y `Reader`"
    assert extraer_comandos(texto) == ["kubectl get pods -n x", "curl http://x", "az login"]
    assert extraer_comandos("`sudo systemctl restart x`") == ["sudo systemctl restart x"]
    assert problemas_de_comandos("Ejecutar kubectl delete pod x", FUENTES, VALORES)
    assert not problemas_de_comandos("Consultar a la identidad de `config-sync` en Azure", FUENTES, VALORES)


def test_commands_without_any_evidence_are_rejected_even_in_direct_answers():
    problema, _ = verificar_respuesta([HumanMessage("hola"), AIMessage("Probá `kubectl delete pod x`")])
    assert problema and "kubectl delete pod x" in problema


def test_literal_quotes_must_be_observed():
    assert problemas_de_citas_literales("«inventado»", FUENTES)
    assert not problemas_de_citas_literales("«`Reader` no alcanza»", FUENTES)


def test_a_hypothesis_is_labelled_but_not_proven():
    """Límite conocido: una hipótesis citada puede ser incorrecta; el control solo exige rótulo y evidencia."""
    texto = re.sub(r"- Probablemente.*", "- Quizás alguien editó el rol a mano. [INC-1038]", VALIDA)
    assert verificar_respuesta(hilo(texto))[0] is None


def test_text_without_sections_is_not_trimmed():
    assert desde_primera_seccion("hola\nmundo") == "hola\nmundo"


# Hipótesis literal de la tercera ejecución real: afirma una revocación que ningún incidente dice.
HIPOTESIS_REAL = (
    "El cambio de modelo de acceso del vault a RBAC revocó implícitamente los permisos de config-sync. El rol Reader "
    "solo autoriza ver metadatos del vault, no leer secretos. [INC-1042] [INC-1038] [keyvault-acceso-denegado.md#0]"
)


def test_real_hypothesis_keeps_only_the_sentences_without_unobserved_changes():
    mensajes = hilo(re.sub(r"- Probablemente.*", HIPOTESIS_REAL, VALIDA))
    problema, resultado = verificar_respuesta(mensajes)
    final = normalizar(mensajes)
    assert problema is None and resultado.tipo == "fundamentada"
    assert "revocó" not in final and "El rol Reader solo autoriza" in final
    assert "[INC-1042] [INC-1038]" in final and "Se omitieron 1 elemento(s)" in final


def test_hypothesis_with_only_an_unobserved_change_is_rejected():
    texto = re.sub(r"- Probablemente.*", "- El rol fue rebajado a Reader. [INC-1038]", VALIDA)
    problema, resultado = verificar_respuesta(hilo(texto))
    assert problema and resultado.tipo == "abstencion"


def test_a_change_stated_by_the_incident_is_not_removed():
    incidente = INCIDENTES["INC-1038"].model_copy(update={"evidencia": ["Auditoría: se revocó el rol Owner"]})
    linea = "- Auditoría: se revocó el rol Owner [INC-1038]"
    texto = "\n".join(
        ["## Hechos", linea, "## Hipótesis", "- Se revocó un rol. [INC-1038]", "## Pasos", "1. Ver. [a.md#0]"]
    )
    texto += "\n## Limitaciones\n- Ninguna."
    assert podar(texto, {"INC-1038": incidente}, [*incidente.evidencia], "") == texto
