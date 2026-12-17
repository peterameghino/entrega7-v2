"""Rúbrica de validación determinista: decide si un diagnóstico puede llegar a la respuesta final.

No depende de un prompt: compara el diagnóstico con la investigación que lo originó. Reutiliza los controles de
respaldo del Módulo 5 (`agent/respaldo.py`) para comandos, citas literales y cambios no observados.

Comprueba:
1. Vigencia: el diagnóstico es de esta consulta y se basó en la investigación actual (no es un artefacto viejo).
2. Referencias: cada fuente citada existe en la investigación (incidentes y fragmentos realmente devueltos).
3. Observaciones: cada una es una frase literal del incidente que cita (los hechos no se parafrasean).
4. Hipótesis: citan evidencia; están redactadas como probables; no afirman cambios ni transiciones de estado que su
   evidencia no dice («revocó», «quedó con», «pasó a tener»); y toda oración que afirma una causa («impidiendo»,
   «causó», «debido a») está matizada.
5. Pasos: citan un fragmento de runbook, sus comandos figuran en él y su texto sale de ese fragmento (al menos el 80 %
   de sus palabras de contenido figuran en el fragmento o en los hechos de los incidentes reunidos).
6. Suficiencia: la evidencia alcanza según el propio analista, hay limitaciones declaradas, y cada incidente que
   nombra la consulta fue consultado y usado. Un diagnóstico "insuficiente" nunca se aprueba.

No comprueba que la interpretación sea correcta: una hipótesis citada puede estar equivocada.
"""

import re
import unicodedata
from collections.abc import Sequence

from agent.respaldo import CAMBIO_NO_OBSERVADO, ORACION, problemas_de_citas_literales, problemas_de_comandos
from agent.schemas import Incidente
from state import ArtefactoDiagnostico, ArtefactoInvestigacion, Validacion

ID_INCIDENTE = re.compile(r"\bINC-[0-9]{4}\b")
MAX_PROBLEMAS = 8
# Verbos que afirman que un estado cambió o es el resultado de algo («quedó con el rol Reader»). Complementan
# CAMBIO_NO_OBSERVADO del Módulo 5 (que no se modifica). Si la evidencia citada no usa la palabra, es una inferencia.
TRANSICION_NO_OBSERVADA = re.compile(
    r"(?i)\b(?:qued(?:ó|o|aron|ando|ado|ada|aría)|dej(?:ó|aron|ando|ado)|pas(?:ó|aron) a (?:tener|ser)|"
    r"fue (?:asignad|cambiad|modificad|quitad|reemplazad|eliminad)\w*|ya no (?:tiene|cuenta|puede))"
)
# Marcas de que una oración es una hipótesis y no un hecho.
HIPOTETICA = re.compile(
    r"(?i)\b(?:probable(?:mente)?|posible(?:mente)?|podr(?:ía|ían)|puede que|sugiere[n]?|parece[n]?|"
    r"presumiblemente|aparentemente|indicar(?:ía|ían)|ser(?:ía|ían)|habr(?:ía|ían)|hipótesis)\b"
)
# Conectores con los que una oración afirma una causa. Una causa no observada solo se admite redactada como probable.
CAUSAL = re.compile(
    r"(?i)\b(?:caus(?:ó|a|aron|ando|ado)|provoc(?:ó|a|aron|ando)|impid(?:ió|iendo|e|en)|imp(?:ide|iden)|"
    r"debido a|por eso|por lo tanto|lo que (?:hace|hizo|provoca|causa|impide)|hac(?:iendo|e) (?:que|fallar)|"
    r"ocasion(?:ó|a|ando)|origin(?:ó|a|ando)|gener(?:ó|ando)|resultando en|en consecuencia)\b"
)
MIN_RESPALDO_PASO = 0.8
_VACIAS = frozenset(
    (
        "de",
        "la",
        "el",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "y",
        "o",
        "u",
        "a",
        "al",
        "del",
        "en",
        "con",
        "por",
        "para",
        "que",
        "se",
        "su",
        "sus",
        "lo",
        "es",
        "son",
        "no",
        "ni",
        "como",
        "mas",
        "más",
        "sin",
        "sobre",
        "entre",
        "este",
        "esta",
        "esto",
        "estos",
        "estas",
        "ese",
        "esa",
        "eso",
        "hay",
        "ya",
        "si",
        "cuando",
        "muy",
        "también",
        "solo",
        "cada",
        "otro",
        "otra",
    )
)


def plano(texto: str) -> str:
    """Comparación tolerante a mayúsculas, espacios, comillas y énfasis; no a cambios de palabras."""
    texto = unicodedata.normalize("NFC", texto).replace("`", "").replace("**", "")
    texto = texto.strip().strip("«»\"'“”").strip()
    return " ".join(texto.split()).casefold().rstrip(".")


def hechos(incidente: Incidente) -> list[str]:
    """Los textos de un incidente que cuentan como hechos observados."""
    return [*incidente.sintomas, *incidente.evidencia, *incidente.cambios_recientes]


def cita_literal(texto: str, fuentes: Sequence[str]) -> bool:
    objetivo = plano(texto)
    return bool(objetivo) and any(objetivo in plano(f) for f in fuentes)


def palabras_de_contenido(texto: str) -> list[str]:
    """Palabras con significado (sin acentos ni mayúsculas, sin palabras vacías ni ids citados)."""
    texto = re.sub(r"\[[^\[\]]*\]|[\w.\-]+\.(?:md|txt)#\d+|\bINC-\d{4}\b", " ", texto)
    llano = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_.:/\-]*[a-z0-9]", llano) if w not in _VACIAS and len(w) > 2]


def respaldo_lexico(texto: str, fuentes: Sequence[str]) -> float:
    """Fracción de las palabras de contenido de `texto` que figuran en las fuentes (1.0 si no tiene ninguna)."""
    palabras = palabras_de_contenido(texto)
    vocabulario = set(palabras_de_contenido(" ".join(fuentes)))
    return sum(p in vocabulario for p in palabras) / len(palabras) if palabras else 1.0


def afirmaciones_no_observadas(texto: str, apoyos: str) -> list[str]:
    """Verbos de cambio o transición del texto que no aparecen en la evidencia citada."""
    apoyos = apoyos.casefold()
    return [
        m.group()
        for patron in (CAMBIO_NO_OBSERVADO, TRANSICION_NO_OBSERVADA)
        for m in patron.finditer(texto)
        if m.group().casefold() not in apoyos
    ]


def _textos_de(investigacion: ArtefactoInvestigacion, id_: str) -> list[str]:
    if incidente := investigacion.incidente(id_):
        return [incidente.titulo, incidente.servicio, *hechos(incidente), *incidente.datos_faltantes]
    fragmento = investigacion.fragmento(id_)
    return [fragmento.texto] if fragmento else []


def validar(
    consulta_id: str, consulta: str, investigacion: ArtefactoInvestigacion, artefacto: ArtefactoDiagnostico
) -> Validacion:
    problemas: list[str] = []
    d = artefacto.diagnostico
    if artefacto.consulta_id != consulta_id or investigacion.consulta_id != consulta_id:
        problemas.append("el diagnóstico o la investigación son de otra consulta")
    if artefacto.basado_en_investigacion != investigacion.version:
        problemas.append(
            f"diagnóstico desactualizado: se basó en la investigación v{artefacto.basado_en_investigacion} y la "
            f"actual es v{investigacion.version}"
        )
    conocidos = set(investigacion.ids())
    textos_fragmentos = [f.texto for f in investigacion.fragmentos]
    observado = " ".join(t for id_ in conocidos for t in _textos_de(investigacion, id_)).casefold()
    valores = (observado + " " + consulta.casefold()).strip()

    for n, obs in enumerate(d.observaciones, 1):
        incidente = investigacion.incidente(obs.fuente)
        if incidente is None:
            problemas.append(f"observación {n}: cita {obs.fuente}, que la investigación no obtuvo")
        elif not cita_literal(obs.texto, hechos(incidente)):
            problemas.append(
                f"observación {n}: no es una frase literal de sintomas, evidencia o cambios_recientes de {obs.fuente}"
            )
    for n, hip in enumerate(d.hipotesis, 1):
        if ajenas := [f for f in hip.fuentes if f not in conocidos]:
            problemas.append(f"hipótesis {n}: cita fuentes que la investigación no obtuvo ({', '.join(ajenas)})")
        apoyos = [t for f in hip.fuentes for t in _textos_de(investigacion, f)]
        if no_observadas := afirmaciones_no_observadas(hip.texto, " ".join(apoyos)):
            problemas.append(
                f"hipótesis {n}: afirma cambios o transiciones que su evidencia no dice ({', '.join(no_observadas)})"
            )
        if not HIPOTETICA.search(hip.texto):
            problemas.append(f"hipótesis {n}: no está redactada como hipótesis; decir que es probable")
        for oracion in ORACION.split(hip.texto):
            if CAUSAL.search(oracion) and not HIPOTETICA.search(oracion):
                problemas.append(
                    f"hipótesis {n}: «{oracion.strip()[:80]}» afirma una causa como hecho; redactarla como probable"
                )
        problemas += [f"hipótesis {n}: {p}" for p in problemas_de_comandos(hip.texto, textos_fragmentos, valores)]
    for n, paso in enumerate(d.pasos, 1):
        if paso.fuente not in {f.id for f in investigacion.fragmentos}:
            problemas.append(f"paso {n}: cita {paso.fuente}, que no es un fragmento devuelto por buscar_runbooks")
            continue
        fuente = _textos_de(investigacion, paso.fuente)
        contexto = fuente + [t for i in investigacion.incidentes for t in [i.incidente.servicio, *hechos(i.incidente)]]
        if (r := respaldo_lexico(paso.texto, contexto)) < MIN_RESPALDO_PASO:
            problemas.append(
                f"paso {n}: solo el {r:.0%} de sus palabras figura en {paso.fuente} o en los incidentes; "
                "usar las palabras del runbook"
            )
        problemas += [f"paso {n}: {p}" for p in problemas_de_comandos(paso.texto, fuente, valores)]
        problemas += [f"paso {n}: {p}" for p in problemas_de_citas_literales(paso.texto, fuente)]

    if not d.evidencia_suficiente:
        problemas.append("el analista declara que la evidencia no alcanza: " + "; ".join(d.faltantes)[:300])
    else:
        if not d.limitaciones:
            problemas.append("no declara limitaciones: decir qué no confirma la evidencia")
        citados = {o.fuente for o in d.observaciones} | {f for h in d.hipotesis for f in h.fuentes}
        for pedido in dict.fromkeys(ID_INCIDENTE.findall(consulta)):
            if investigacion.incidente(pedido) is None:
                problemas.append(f"la consulta pide {pedido} y la investigación no lo obtuvo")
            elif pedido not in citados:
                problemas.append(f"la consulta pide {pedido} y el diagnóstico no lo usa")
    problemas = list(dict.fromkeys(problemas))[:MAX_PROBLEMAS]
    return Validacion(
        consulta_id=consulta_id,
        diagnostico_version=artefacto.version,
        investigacion_version=investigacion.version,
        aprobado=not problemas,
        problemas=problemas,
    )
