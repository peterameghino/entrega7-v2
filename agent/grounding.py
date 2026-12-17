"""Verificación determinista de la respuesta final contra lo que devolvieron las herramientas en el hilo.

Comprueba que las citas existan y, con `respaldo.py`, que los comandos, las citas literales y los hechos figuren en lo
observado. No comprueba que el modelo haya interpretado bien los fragmentos.
"""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from rag.schemas import MENSAJE_ABSTENCION

from .prompts import MENSAJE_LIMITE
from .respaldo import (
    ENTRE_CORCHETES,
    ID_FRAGMENTO,
    ID_INCIDENTE,
    desde_primera_seccion,
    podar,
    problemas_de_citas_literales,
    problemas_de_comandos,
    problemas_de_estructura,
)
from .schemas import Incidente, ResultadoHerramienta, ResultadoTurno

MAX_PROBLEMAS = 6  # los que se le informan al modelo en una corrección


def ultimo_turno(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Mensajes desde la última pregunta del usuario."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return list(messages[i:])
    return list(messages)


def resultados(messages: Sequence[AnyMessage]) -> list[ResultadoHerramienta]:
    encontrados = []
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                encontrados.append(ResultadoHerramienta.model_validate_json(str(m.content)))
            except ValidationError:
                continue  # un resultado ilegible no aporta evidencia
    return encontrados


def verificar_respuesta(messages: Sequence[AnyMessage]) -> tuple[str | None, ResultadoTurno]:
    """Devuelve (problema, resultado). Si hay problema, el resultado es la abstención que reemplaza a la respuesta."""
    texto = normalizar(messages)
    if texto == MENSAJE_LIMITE:
        return None, ResultadoTurno(tipo="limite")

    del_hilo, del_turno = resultados(messages), resultados(ultimo_turno(messages))
    fragmentos = list(dict.fromkeys(ID_FRAGMENTO.findall(texto)))
    incidentes = list(dict.fromkeys(ID_INCIDENTE.findall(" ".join(ENTRE_CORCHETES.findall(texto)))))
    ids_fragmentos = {f.id for r in del_hilo for f in r.fragmentos}
    ids_incidentes = {r.incidente.id for r in del_hilo if r.incidente}
    abstencion = ResultadoTurno(tipo="abstencion")

    ajenas = [c for c in fragmentos if c not in ids_fragmentos] + [c for c in incidentes if c not in ids_incidentes]
    if ajenas:
        return f"cita ids que ninguna herramienta devolvió ({', '.join(ajenas)[:200]}).", abstencion
    se_abstiene = MENSAJE_ABSTENCION.rstrip(".") in texto
    busco = any(r.herramienta == "buscar_runbooks" for r in del_turno)
    if busco and not fragmentos and not se_abstiene:
        return (
            "buscaste en los runbooks, pero no citas ningún fragmento ni usas el mensaje exacto de abstención.",
            abstencion,
        )
    if not fragmentos and not incidentes and not se_abstiene and any(r.incidente for r in del_turno):
        return "usas datos de un incidente sin citar su id entre corchetes.", abstencion

    if se_abstiene and not fragmentos:  # se reduce al mensaje exacto: lo demás no llega al usuario
        return None, ResultadoTurno(tipo="abstencion", incidentes=incidentes)
    if problemas := _problemas_de_respaldo(texto, messages, _es_informe(del_turno, bool(fragmentos))):
        return "; ".join(problemas[:MAX_PROBLEMAS]) + ".", abstencion
    if fragmentos:
        return None, ResultadoTurno(tipo="fundamentada", fuentes=fragmentos, incidentes=incidentes)
    return None, ResultadoTurno(tipo="solo_incidente" if incidentes else "directa", incidentes=incidentes)


def _es_informe(del_turno: Sequence[ResultadoHerramienta], cita_fragmentos: bool) -> bool:
    """El turno consultó un incidente y responde con runbooks: exige Hechos, Hipótesis, Pasos y Limitaciones."""
    return cita_fragmentos and any(r.incidente for r in del_turno)


def normalizar(messages: Sequence[AnyMessage]) -> str:
    """Texto de la respuesta. En un informe de incidente, sin el preámbulo ni los elementos sin respaldo."""
    texto = str(messages[-1].text)
    if not _es_informe(resultados(ultimo_turno(messages)), bool(ID_FRAGMENTO.search(texto))):
        return texto
    incidentes, fuentes, valores = _observado(messages)
    texto = desde_primera_seccion(texto)
    podado = podar(texto, incidentes, fuentes, valores)
    # Si al podar no queda un informe completo, se conserva para que el rechazo explique cada problema.
    return texto if problemas_de_estructura(podado, incidentes) else podado


def _observado(messages: Sequence[AnyMessage]) -> tuple[dict[str, Incidente], list[str], str]:
    """Incidentes, textos que respaldan afirmaciones y texto del que pueden salir los valores de un comando."""
    del_hilo = resultados(messages)
    incidentes = {r.incidente.id: r.incidente for r in del_hilo if r.incidente}
    fuentes = [f.texto for r in del_hilo for f in r.fragmentos]
    for incidente in incidentes.values():
        for valor in incidente.model_dump().values():
            fuentes += valor if isinstance(valor, list) else [valor]
    preguntas = [m.text for m in messages if isinstance(m, HumanMessage)]
    return incidentes, fuentes, " ".join([*fuentes, *preguntas]).casefold()


def _problemas_de_respaldo(texto: str, messages: Sequence[AnyMessage], informe: bool) -> list[str]:
    incidentes, fuentes, valores = _observado(messages)
    problemas = problemas_de_comandos(texto, fuentes, valores) + problemas_de_citas_literales(texto, fuentes)
    return problemas + (problemas_de_estructura(texto, incidentes) if informe else [])
