"""Controles deterministas de respaldo: comandos, citas literales y estructura de la respuesta a un incidente.

Las citas por id prueban que la fuente existe, no que la frase se siga de ella. Estos controles reducen esa distancia:

- un comando se acepta solo si figura en una fuente observada (los `<marcadores>` se completan con valores observados);
- los hechos de un incidente son citas «literales» de ese incidente: una paráfrasis no pasa por hecho;
- la interpretación va aparte, rotulada como hipótesis, y cada paso recomendado cita su runbook;
- en un informe, lo que no cumple se omite y la omisión se declara en Limitaciones (`podar`).

No interpretan el texto: una hipótesis puede ser incorrecta y un paso puede resumir mal el fragmento que cita.
"""

import re
import shlex
import unicodedata
from collections.abc import Mapping, Sequence

from .schemas import Incidente

ID_FRAGMENTO = re.compile(r"[\w.\-]+\.(?:md|txt)#\d+")
ID_INCIDENTE = re.compile(r"\bINC-\d+\b")
ENTRE_CORCHETES = re.compile(r"\[[^\[\]]*\]")

_CLIS = "kubectl|az|helm|terraform|docker|cmctl|crictl|openssl|psql|curl|wget|ssh|git|systemctl|rm|bash|sh|python|pip"
_ES_CLI = re.compile(rf"(?:sudo\s+)?(?:{_CLIS})\s+\S")
_ES_SQL = re.compile(r"(?:SELECT|SHOW|ALTER|UPDATE|DELETE|INSERT|DROP|CREATE|GRANT|REVOKE|SET|VACUUM)\s+\S")
_EN_PROSA = re.compile(r"(?<![\w`./-])(?:kubectl|az|helm|terraform|cmctl|crictl|psql)\s+[a-z][\w-]*")
_BLOQUE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
_INLINE = re.compile(r"`([^`]+)`")
_MARCADOR = re.compile(r"<[^<>]+>")
_CITA_LITERAL = re.compile(r"«([^«»]*)»")
# Verbos que afirman un cambio de permisos o de estado. Si el incidente no usa esa palabra, es una inferencia: la
# evidencia dice cómo está algo, no que "fue rebajado" o que le "revocaron" un permiso.
CAMBIO_NO_OBSERVADO = re.compile(r"(?i)rebaj|degrad|reduj|reducid|revoc|perdi[oó]|perdido|downgrade|quitaron|quitado")
ORACION = re.compile(r"(?<=[.;])\s+(?=\S)")
MIN_CITA = 10
MAX_ROTULO = 40

SECCIONES = ("hechos", "hipotesis", "pasos", "limitaciones")
_TITULO = re.compile(r"^\s*(?:#{1,6}\s+(?P<a>.+?)|\*\*(?P<b>[^*]+)\*\*:?)\s*$")
_ITEM_NUMERADO = re.compile(r"^(?:#{1,6}\s+)?(?:\*\*)?\d+[.)]\s")
_ITEM = re.compile(r"^[-*•]\s")


def _una_linea(texto: str) -> str:
    return " ".join(texto.replace("`", "").replace("**", "").split())


def _plano(texto: str) -> str:
    """Sin énfasis de Markdown, sin distinguir mayúsculas y con un solo espacio entre palabras."""
    return _una_linea(texto).casefold()


# --- Comandos ------------------------------------------------------------------------------------------------------


def extraer_comandos(texto: str) -> list[str]:
    """Comandos de shell y sentencias SQL escritos como código, uno por línea y por segmento de un pipeline."""
    lineas: list[str] = []
    for bloque in _BLOQUE.findall(texto):
        lineas += re.sub(r"\s*\\\s*\n\s*", " ", bloque).splitlines()
    lineas += [" ".join(c.split()) for c in _INLINE.findall(_BLOQUE.sub(" ", texto))]
    comandos = []
    for linea in lineas:
        linea = re.sub(r"\s+#\s.*$", "", linea.strip()).removeprefix("$ ").strip()
        if _ES_SQL.match(linea):
            comandos.append(linea.rstrip(";"))
            continue
        # El `<` de un marcador no es una redirección; `|`, `&&` y `;` separan comandos.
        comandos += [s for s in re.split(r"\s*(?:\|\||&&|\||;)\s*", linea) if _ES_CLI.match(s)]
    return list(dict.fromkeys(comandos))


def _tokens(comando: str) -> tuple[list[str], dict[str, str]]:
    try:
        partes = shlex.split(comando)
    except ValueError:
        partes = comando.split()
    posicionales: list[str] = []
    opciones: dict[str, str] = {}
    i = 0
    while i < len(partes):
        p = partes[i]
        if p.startswith("-") and len(p) > 1:
            nombre, _, valor = p.partition("=")
            if not valor and i + 1 < len(partes) and not partes[i + 1].startswith("-"):
                i += 1
                valor = partes[i]
            opciones[nombre] = valor
        else:
            posicionales.append(p)
        i += 1
    return posicionales, opciones


def _token_respaldado(token: str, fuente: str, valores: str) -> bool:
    if token == fuente or _MARCADOR.fullmatch(token):
        return True
    if not _MARCADOR.search(fuente):
        return False
    patron = "(.+)".join(re.escape(x) for x in _MARCADOR.split(fuente))
    if not (m := re.fullmatch(patron, token)):
        return False
    return all(
        _MARCADOR.fullmatch(v) or re.search(rf"(?<![\w-]){re.escape(v.casefold())}(?![\w-])", valores)
        for v in m.groups()
    )


def comando_respaldado(comando: str, fuentes: Sequence[str], valores: str) -> bool:
    """`fuentes`: textos observados. `valores`: texto plano de donde pueden salir los valores de los marcadores."""
    if any(_contiene(_una_linea(f), _una_linea(comando)) for f in fuentes):
        return True
    posicionales, opciones = _tokens(comando)
    for fuente in (c for f in fuentes for c in extraer_comandos(f)):
        pos_f, op_f = _tokens(fuente)
        if (
            len(posicionales) <= len(pos_f)
            and all(_token_respaldado(a, b, valores) for a, b in zip(posicionales, pos_f, strict=False))
            and all(k in op_f and _token_respaldado(v, op_f[k], valores) for k, v in opciones.items())
        ):
            return True
    return False


def _contiene(texto: str, parte: str) -> bool:
    """`parte` aparece con límites de palabra (para no aceptar el prefijo de otro comando u opción)."""
    return re.search(rf"(?<![\w-]){re.escape(parte)}(?![\w-])", texto) is not None


def problemas_de_comandos(texto: str, fuentes: Sequence[str], valores: str) -> list[str]:
    problemas = [
        f"el comando `{c[:120]}` no figura en ninguna fuente: copiarlo tal cual, con sus <marcadores>, o quitarlo"
        for c in extraer_comandos(texto)
        if not comando_respaldado(c, fuentes, valores)
    ]
    prosa = _CITA_LITERAL.sub(" ", _INLINE.sub(" ", _BLOQUE.sub(" ", texto)))
    for mencion in dict.fromkeys(_EN_PROSA.findall(prosa)):
        if not any(_contiene(_una_linea(f), mencion) for f in fuentes):
            problemas.append(f"el comando '{mencion}' no figura en ninguna fuente")
    return problemas


# --- Citas literales -----------------------------------------------------------------------------------------------


def problemas_de_citas_literales(texto: str, fuentes: Sequence[str]) -> list[str]:
    """Todo lo que esté entre «» tiene que aparecer, palabra por palabra, en algo observado."""
    return [
        f"la cita «{c[:80]}» no es literal"
        for c in dict.fromkeys(_CITA_LITERAL.findall(texto))
        if not any(_plano(c) in _plano(f) for f in fuentes)
    ]


def _textos(incidente: Incidente) -> list[str]:
    return [
        incidente.titulo,
        incidente.servicio,
        *incidente.sintomas,
        *incidente.evidencia,
        *incidente.cambios_recientes,
        *incidente.datos_faltantes,
    ]


def _problema_de_hecho(linea: str, incidentes: Mapping[str, Incidente]) -> str | None:
    original = linea
    citados = [i for i in ID_INCIDENTE.findall(" ".join(ENTRE_CORCHETES.findall(linea))) if i in incidentes]
    citas = _CITA_LITERAL.findall(linea)
    if len(citados) != 1:
        return f"en Hechos, '{linea[:60]}' debe ser una cita «literal» de un incidente seguida de su id [INC-0000]"
    textos = [_plano(t) for t in _textos(incidentes[citados[0]])]
    if not citas:  # sin comillas, toda la línea tiene que ser literal
        citas = [ENTRE_CORCHETES.sub("", linea).strip(" -*•.\t")]
        linea = ""
    if not all(len(c.strip()) >= MIN_CITA and any(_plano(c) in t for t in textos) for c in citas):
        return f"en Hechos, '{original[:60]}' no es literal de {citados[0]}"
    resto = ENTRE_CORCHETES.sub("", _CITA_LITERAL.sub("", linea)).replace("**", "").strip(" -*•.,;:\t")
    resto = re.sub(r"^\d+[.)]\s*", "", resto)
    if len(resto) > MAX_ROTULO:
        return f"en Hechos, '{linea[:60]}' agrega texto propio a la cita: la interpretación va en Hipótesis"
    return None


# --- Estructura de la respuesta a un incidente -----------------------------------------------------------------------


def _seccion(titulo: str) -> str | None:
    plano = unicodedata.normalize("NFKD", titulo.casefold()).encode("ascii", "ignore").decode()
    return next((s for s in SECCIONES if re.match(rf"[\W\d]*{s}\b", plano)), None)


def desde_primera_seccion(texto: str) -> str:
    """Quita el preámbulo conversacional anterior al primer título ("Ahora tengo toda la información...")."""
    lineas = texto.splitlines()
    for i, linea in enumerate(lineas):
        m = _TITULO.match(linea)
        if m and _seccion(m["a"] or m["b"]):
            return "\n".join(lineas[i:])
    return texto


def _partir(texto: str) -> tuple[dict[str, list[str]], list[str]]:
    secciones: dict[str, list[str]] = {}
    desconocidos: list[str] = []
    actual: str | None = None
    for linea in texto.splitlines():
        m = _TITULO.match(linea)
        titulo = (m["a"] or m["b"]).strip("* ") if m else ""
        if m and _seccion(titulo):
            actual = _seccion(titulo)
            secciones.setdefault(str(actual), [])
        elif m and linea.lstrip().startswith("#") and not (actual == "pasos" and _ITEM_NUMERADO.match(linea)):
            desconocidos.append(titulo)
            actual = None
        elif actual and linea.strip() not in ("", "---", "***"):
            secciones[actual].append(linea)
    return secciones, desconocidos


def _items(lineas: Sequence[str]) -> list[str]:
    """Agrupa por ítem de primer nivel: un paso incluye sus sublíneas y su bloque de código."""
    inicio = next((p for p in (_ITEM_NUMERADO, _ITEM) if any(p.match(x) for x in lineas)), None)
    items: list[list[str]] = []
    for linea in lineas:
        if not items or inicio is None or inicio.match(linea):
            items.append([])
        items[-1].append(linea)
    return ["\n".join(i) for i in items]


def problemas_de_estructura(texto: str, incidentes: Mapping[str, Incidente]) -> list[str]:
    secciones, desconocidos = _partir(texto)
    faltan = [s for s in SECCIONES if not secciones.get(s)]
    if faltan:
        return [
            f"faltan secciones ({', '.join(faltan)}): usar exactamente los títulos ## Hechos, ## Hipótesis, ## Pasos y "
            "## Limitaciones"
        ]
    problemas = [f"sección no permitida: {d[:40]}" for d in desconocidos]
    for item in (i for s in SECCIONES for i in _items(secciones[s])):
        if _afirma_cambio_no_observado(item, incidentes):
            problemas.append(f"'{item.strip()[:60]}' afirma un cambio que el incidente no dice")
    for linea in secciones["hechos"]:
        if problema := _problema_de_hecho(linea.strip(), incidentes):
            problemas.append(problema)
    for item in _items(secciones["hipotesis"]):
        if not ID_FRAGMENTO.search(item) and not ID_INCIDENTE.search(" ".join(ENTRE_CORCHETES.findall(item))):
            problemas.append(f"en Hipótesis, '{item.strip()[:60]}' no cita la evidencia en que se apoya")
    for item in _items(secciones["pasos"]):
        if not ID_FRAGMENTO.search(item):
            problemas.append(f"en Pasos, '{item.strip()[:60]}' no cita un fragmento de runbook")
    return problemas


TITULOS = {"hechos": "Hechos", "hipotesis": "Hipótesis", "pasos": "Pasos", "limitaciones": "Limitaciones"}


def podar(texto: str, incidentes: Mapping[str, Incidente], fuentes: Sequence[str], valores: str) -> str:
    """Quita del informe cada hecho, hipótesis, paso o limitación sin respaldo y declara cuántos quitó.

    Es determinista y solo elimina: nunca agrega ni reescribe afirmaciones. Si nada se quita, devuelve el mismo texto.
    """
    secciones, desconocidos = _partir(texto)
    quitados = len(desconocidos)
    partes = []
    for nombre in SECCIONES:
        lineas = secciones.get(nombre, [])
        items = [x for x in lineas if x.strip()] if nombre == "hechos" else _items(lineas)
        if nombre == "hipotesis":
            items, oraciones = _sin_cambios_no_observados(items, incidentes)
            quitados += oraciones
        validos = [i for i in items if not _problemas_de_item(nombre, i, incidentes, fuentes, valores)]
        quitados += len(items) - len(validos)
        if validos or nombre == "limitaciones":
            partes.append("\n".join([f"## {TITULOS[nombre]}", *validos]))
    if not quitados:
        return texto
    aviso = f"- Se omitieron {quitados} elemento(s) de la respuesta del modelo que no tenían respaldo en la evidencia."
    return "\n\n".join(partes) + f"\n{aviso}"


def _afirma_cambio_no_observado(texto: str, incidentes: Mapping[str, Incidente]) -> bool:
    observado = " ".join(t for i in incidentes.values() for t in _textos(i)).casefold()
    return any(m.group().casefold() not in observado for m in CAMBIO_NO_OBSERVADO.finditer(texto))


def _sin_cambios_no_observados(items: Sequence[str], incidentes: Mapping[str, Incidente]) -> tuple[list[str], int]:
    """Quita solo las oraciones que afirman un cambio no observado; el resto de la hipótesis se conserva."""
    limpios: list[str] = []
    quitadas = 0
    for item in items:
        oraciones = ORACION.split(item)
        validas = [o for o in oraciones if not _afirma_cambio_no_observado(o, incidentes)]
        quitadas += len(oraciones) - len(validas)
        if re.search(r"[^\W\d_]{3}", ENTRE_CORCHETES.sub("", " ".join(validas))):  # queda algo más que citas
            limpios.append(" ".join(validas) if len(validas) < len(oraciones) else item)
    return limpios, quitadas


def _problemas_de_item(
    seccion: str, item: str, incidentes: Mapping[str, Incidente], fuentes: Sequence[str], valores: str
) -> list[str]:
    problemas = problemas_de_comandos(item, fuentes, valores) + problemas_de_citas_literales(item, fuentes)
    if _afirma_cambio_no_observado(item, incidentes):
        problemas.append("afirma un cambio que el incidente no dice")
    if seccion == "hechos" and (problema := _problema_de_hecho(item.strip(), incidentes)):
        problemas.append(problema)
    con_incidente = ID_INCIDENTE.search(" ".join(ENTRE_CORCHETES.findall(item)))
    if seccion == "hipotesis" and not ID_FRAGMENTO.search(item) and not con_incidente:
        problemas.append("hipótesis sin evidencia")
    if seccion == "pasos" and not ID_FRAGMENTO.search(item):
        problemas.append("paso sin fragmento")
    return problemas
