"""Paso 1 del RAG: leer los documentos de `data/`, limpiarlos y dividirlos en chunks por tokens.

- Fuente de verdad: los archivos `.md` y `.txt` de la carpeta `data/` del proyecto (no recursivo).
- Limpieza: Unicode NFC, saltos de línea uniformes, sin caracteres de control ni espacios sobrantes.
- Chunking del Módulo 3 (ChromaDB): ventanas de 500 tokens con 50 tokens de solapamiento, contadas con el tokenizador
  `cl100k_base` (tiktoken). Los cortes se hacen sobre posiciones de caracteres del texto original, así un chunk nunca
  parte una letra acentuada.
- Chunking del Módulo 4 (Pinecone + BM25): `RecursiveCharacterTextSplitter` de LangChain con tamaño medido en tokens
  `cl100k_base` (600 tokens, solapamiento 80). Corta primero por párrafos, luego por líneas, palabras y caracteres.
- Tamaño mínimo: el RAG local y el corpus ampliado no producen chunks de menos de `MIN_CHUNK_TOKENS` (500), salvo que el
  documento entero sea más corto. El corpus original del Módulo 4 conserva su chunking publicado, sin mínimo.
- Categoría: cada documento la declara en una línea `Categoría: <nombre>` cerca del título.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_text_splitters import RecursiveCharacterTextSplitter

from errors import KnowledgeBaseError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUPPORTED_SUFFIXES = (".md", ".txt")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOKENIZER_NAME = "cl100k_base"

# Módulo 4: chunking recursivo para Pinecone y BM25 (el índice local del Módulo 3 conserva 500/50).
RECURSIVE_CHUNK_SIZE = 600
RECURSIVE_CHUNK_OVERLAP = 80
DEFAULT_CATEGORY = "general"

# Mínimo de tokens por chunk: los fragmentos más cortos se unen a un vecino en lugar de indexarse sueltos.
MIN_CHUNK_TOKENS = 500
EMBEDDING_MAX_TOKENS = 8192  # entrada máxima de jina-embeddings-v2-base-es: lo que exceda se truncaría en silencio
# Límite que aplica fastembed si no se configura otro (el tokenizer del modelo declara 512). El corpus original del
# Módulo 4 se indexó y midió con él, así que lo conserva.
EMBEDDING_LEGACY_TOKENS = 512


@dataclass(frozen=True)
class Chunk:
    """Un fragmento de un documento, con la metadata que se guarda en ChromaDB."""

    documento: str  # nombre del archivo en data/, p. ej. "azure-api-throttling.md"
    titulo: str
    indice: int  # posición del chunk dentro del documento (0, 1, ...)
    total: int
    texto: str
    tokens: int
    categoria: str = DEFAULT_CATEGORY  # solo la usa el Módulo 4; no forma parte de la metadata de ChromaDB

    @property
    def id(self) -> str:
        """Identificador estable: es también la referencia que cita el modelo (p. ej. "azure-api-throttling.md#0")."""
        return f"{self.documento}#{self.indice}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.texto.encode("utf-8")).hexdigest()

    def metadata(self) -> dict[str, str | int]:
        return {
            "documento": self.documento,
            "titulo": self.titulo,
            "fragmento": self.indice,
            "total_fragmentos": self.total,
            "tokens": self.tokens,
            "sha256": self.sha256,
        }


class TokenEncoding(Protocol):
    """Lo que el chunking necesita de un tokenizador (lo cumple `tiktoken.Encoding`)."""

    def encode(self, text: str) -> list[int]: ...

    def decode_with_offsets(self, tokens: list[int]) -> tuple[str, list[int]]: ...


def get_encoding() -> TokenEncoding:
    import tiktoken  # import diferido: la primera carga descarga y cachea la tabla de tokens

    try:
        return tiktoken.get_encoding(TOKENIZER_NAME)
    except Exception as exc:  # sin conexión en la primera ejecución
        raise KnowledgeBaseError(
            f"No se pudo cargar el tokenizador {TOKENIZER_NAME} ({type(exc).__name__}). La primera ejecución descarga "
            "su tabla de tokens (~1.7 MB, sin credenciales): verificar la conexión a internet y volver a ejecutar."
        ) from None


def discover_documents(data_dir: Path = DATA_DIR) -> list[Path]:
    """Archivos `.md`/`.txt` de `data_dir`, ordenados por nombre. Error si no hay ninguno."""
    if not data_dir.is_dir():
        raise KnowledgeBaseError(f"No existe la carpeta de documentos: {data_dir}")
    paths = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not paths:
        raise KnowledgeBaseError(f"No hay documentos .md ni .txt en {data_dir}")
    return paths


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏⁠﻿]")


def clean_text(text: str) -> str:
    """Normaliza sin cambiar el contenido: NFC, saltos `\\n`, sin caracteres de control ni espacios o líneas extra."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text.replace("\t", " "))
    lines = [re.sub(r"(?<=\S) {2,}", " ", line).rstrip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_title(text: str, fallback: str) -> str:
    """Primer encabezado Markdown (`# ...`) o, si no hay, la primera línea no vacía."""
    for line in text.splitlines():
        if line.strip():
            return line.lstrip("#").strip()[:200] or fallback
    return fallback


_CATEGORY_LINE = re.compile(r"^\s*Categor[ií]a:\s*(\S.*?)\s*$", re.MULTILINE | re.IGNORECASE)


def extract_category(text: str) -> str:
    """Valor de la primera línea `Categoría: <nombre>` (en minúsculas) o `general` si el documento no la declara."""
    match = _CATEGORY_LINE.search(text)
    return match.group(1).lower()[:60] if match else DEFAULT_CATEGORY


def split_tokens(
    text: str,
    encoding: TokenEncoding,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_tokens: int = 0,
) -> list[tuple[str, int]]:
    """Divide `text` en ventanas de `chunk_size` tokens que se solapan `overlap` tokens.

    Devuelve (texto del chunk, cantidad de tokens). Cada chunk empieza `chunk_size - overlap` tokens después del
    anterior; el último puede ser más corto. Un texto de hasta `chunk_size` tokens produce un único chunk.

    Con `min_tokens`, si la última ventana tiene menos tokens que ese mínimo, la anterior se extiende hasta el final del
    texto: no se pierde ni se repite contenido, y el chunk resultante tiene como máximo
    `chunk_size + min_tokens - 1 - overlap` tokens (949 con 500/50/500).
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("Se requiere 0 <= overlap < chunk_size")
    if not 0 <= min_tokens <= chunk_size:
        raise ValueError("Se requiere 0 <= min_tokens <= chunk_size")
    tokens = encoding.encode(text)
    if not tokens:
        return []
    _, offsets = encoding.decode_with_offsets(tokens)  # offsets[i] = carácter donde empieza el token i
    chunks: list[tuple[str, int]] = []
    start = 0
    while True:
        end = min(start + chunk_size, len(tokens))
        if end < len(tokens) and len(tokens) - (end - overlap) < min_tokens:
            end = len(tokens)  # la ventana siguiente sería la última y quedaría corta: se une a esta
        char_end = offsets[end] if end < len(tokens) else len(text)
        chunks.append((text[offsets[start] : char_end].strip(), end - start))
        if end == len(tokens):
            return chunks
        start = end - overlap


def load_chunks(
    data_dir: Path = DATA_DIR,
    encoding: TokenEncoding | None = None,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_tokens: int | None = None,
) -> list[Chunk]:
    """Lee, limpia y divide todos los documentos de `data_dir`, conservando el nombre de archivo de origen.

    `min_tokens` es por defecto `MIN_CHUNK_TOKENS`, acotado por `chunk_size`.
    """
    if min_tokens is None:
        min_tokens = min(MIN_CHUNK_TOKENS, chunk_size)
    encoding = encoding or get_encoding()
    chunks: list[Chunk] = []
    for path in discover_documents(data_dir):
        text = clean_text(path.read_text(encoding="utf-8"))
        windows = split_tokens(text, encoding, chunk_size=chunk_size, overlap=overlap, min_tokens=min_tokens)
        parts = [(t, n) for t, n in windows if t]
        title = extract_title(text, path.stem)
        chunks += [
            Chunk(documento=path.name, titulo=title, indice=i, total=len(parts), texto=t, tokens=n)
            for i, (t, n) in enumerate(parts)
        ]
    return _check_embedding_limit(chunks)


def recursive_splitter(
    encoding: TokenEncoding,
    *,
    chunk_size: int = RECURSIVE_CHUNK_SIZE,
    overlap: int = RECURSIVE_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """`RecursiveCharacterTextSplitter` cuyo tamaño se mide en tokens del tokenizador dado.

    Es lo mismo que `RecursiveCharacterTextSplitter.from_tiktoken_encoder("cl100k_base", ...)`, pero recibe el
    tokenizador como parámetro para que los tests usen uno falso sin red.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("Se requiere 0 <= overlap < chunk_size")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=lambda text: len(encoding.encode(text)),
        separators=["\n\n", "\n", " ", ""],
    )


def _check_embedding_limit(chunks: list[Chunk]) -> list[Chunk]:
    too_long = [c.id for c in chunks if c.tokens > EMBEDDING_MAX_TOKENS]
    if too_long:
        raise KnowledgeBaseError(
            f"Chunks por encima del límite del modelo de embeddings ({EMBEDDING_MAX_TOKENS} tokens): "
            + ", ".join(too_long)
        )
    return chunks


def merge_short_chunks(text: str, pieces: list[str], encoding: TokenEncoding, min_tokens: int) -> list[str]:
    """Une piezas consecutivas de `text` hasta que cada chunk tenga al menos `min_tokens` tokens.

    Trabaja con posiciones de caracteres: un chunk unido es el tramo de `text` entre el inicio de su primera pieza y el
    final de la última, así el solapamiento interno no se duplica. Si la cola queda corta, se une al chunk
    anterior; si todo el texto es más corto que el mínimo, queda un único chunk corto.
    """
    spans: list[tuple[int, int]] = []
    search = 0
    for piece in pieces:
        start = text.find(piece, search)
        if start < 0:
            raise KnowledgeBaseError("El splitter devolvió un fragmento que no está en el documento")
        spans.append((start, start + len(piece)))
        search = start + 1
    end = 0
    for start, stop in [*spans, (len(text), len(text))]:
        if text[end:start].strip():  # nunca se pierde contenido en silencio (p. ej. texto repetido y ambiguo)
            raise KnowledgeBaseError("Los fragmentos del splitter no cubren todo el documento")
        end = max(end, stop)

    def tokens(span: tuple[int, int]) -> int:
        return len(encoding.encode(text[span[0] : span[1]].strip()))

    merged: list[tuple[int, int]] = []
    for span in spans:
        if merged and tokens(merged[-1]) < min_tokens:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span[1]))
        else:
            merged.append(span)
    if len(merged) > 1 and tokens(merged[-1]) < min_tokens:
        last = merged.pop()
        merged[-1] = (merged[-1][0], max(merged[-1][1], last[1]))
    return [text[start:end].strip() for start, end in merged]


def load_recursive_chunks(
    data_dir: Path = DATA_DIR,
    encoding: TokenEncoding | None = None,
    *,
    chunk_size: int = RECURSIVE_CHUNK_SIZE,
    overlap: int = RECURSIVE_CHUNK_OVERLAP,
    min_tokens: int = 0,
) -> list[Chunk]:
    """Corpus del Módulo 4: los mismos documentos de `data_dir`, divididos con `RecursiveCharacterTextSplitter`.

    Es determinista: el mismo `data/` produce siempre los mismos chunks con los mismos ids (`<archivo>#<n>`). Ese
    corpus es la única fuente de los dos caminos de recuperación (Pinecone y BM25). Con `min_tokens`, los chunks más
    cortos se unen a un vecino (`merge_short_chunks`).
    """
    encoding = encoding or get_encoding()
    splitter = recursive_splitter(encoding, chunk_size=chunk_size, overlap=overlap)
    chunks: list[Chunk] = []
    for path in discover_documents(data_dir):
        text = clean_text(path.read_text(encoding="utf-8"))
        parts = [t.strip() for t in splitter.split_text(text) if t.strip()]
        if min_tokens:
            parts = merge_short_chunks(text, parts, encoding, min_tokens)
        title, category = extract_title(text, path.stem), extract_category(text)
        chunks += [
            Chunk(
                documento=path.name,
                titulo=title,
                indice=i,
                total=len(parts),
                texto=t,
                tokens=len(encoding.encode(t)),
                categoria=category,
            )
            for i, t in enumerate(parts)
        ]
    return _check_embedding_limit(chunks)


# --- Corpus del Módulo 4 -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Corpus:
    """Conjunto de documentos indexado en Pinecone, con su chunking mínimo y su namespace reservado (si tiene)."""

    nombre: str
    dirs: tuple[Path, ...]
    min_tokens: int = 0
    namespace: str | None = None  # None: el namespace configurado en el entorno
    embedding_tokens: int = EMBEDDING_MAX_TOKENS  # tokens de cada chunk que llegan al modelo de embeddings


# El corpus publicado en la Pre-entrega 4: no cambia, para que sus resultados sigan siendo reproducibles.
CORPUS_ORIGINAL = Corpus("original", (DATA_DIR,), embedding_tokens=EMBEDDING_LEGACY_TOKENS)
# El original más documentos técnicamente parecidos, con mínimo de 500 tokens y en un namespace propio.
CORPUS_AMPLIADO = Corpus(
    "ampliado", (DATA_DIR, PROJECT_ROOT / "data_ampliado"), MIN_CHUNK_TOKENS, "feedback-validation"
)
CORPORA = {c.nombre: c for c in (CORPUS_ORIGINAL, CORPUS_AMPLIADO)}


def load_corpus(corpus: Corpus, encoding: TokenEncoding | None = None) -> list[Chunk]:
    """Chunks recursivos de todas las carpetas de un corpus. Los nombres de archivo no se pueden repetir (son el id)."""
    encoding = encoding or get_encoding()
    names = [p.name for folder in corpus.dirs for p in discover_documents(folder)]
    if len(set(names)) != len(names):
        raise KnowledgeBaseError("Hay un nombre de documento repetido entre las carpetas del corpus")
    return [c for folder in corpus.dirs for c in load_recursive_chunks(folder, encoding, min_tokens=corpus.min_tokens)]
