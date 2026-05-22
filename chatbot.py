import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# Cliente para LM Studio (OpenAI-compatible)
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"  # LM Studio suele ignorar la API key, pero es obligatoria
)

# Cargar modelo de embeddings (el mismo que en indexer.py)
modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Conectar a ChromaDB
chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_or_create_collection(name="documentos")

# Historial en memoria: {session_id: [{"rol": "user"/"assistant", "contenido": "..."}]}
HISTORIAL = {}


def recuperar_fragmentos(pregunta: str, n_resultados: int = 5):
    embedding_query = modelo.encode(pregunta).tolist()

    # 1. Recuperación por embeddings
    resultados = collection.query(
        query_embeddings=[embedding_query],
        n_results=n_resultados
    )

    documentos = resultados["documents"][0]
    metadatos = resultados["metadatas"][0]

    # 2. Recuperación por palabras clave (búsqueda clásica)
    keywords = ["criatura", "criaturas", "monstruo", "monstruos", "bestiario"]
    docs_keyword = []
    metas_keyword = []

    for doc, meta in zip(documentos, metadatos):
        if any(k in doc.lower() for k in keywords):
            docs_keyword.append(doc)
            metas_keyword.append(meta)

    # 3. Si NO se encontró nada por embeddings, forzar bestiario
    if not docs_keyword:
        # Buscar chunks del bestiario manualmente
        resultados_bestiario = collection.get(where={"filename": "bestiario_basico.txt"})
        if resultados_bestiario and resultados_bestiario["documents"]:
            # Añadir los primeros 2 chunks del bestiario
            docs_keyword.extend(resultados_bestiario["documents"][:2])
            metas_keyword.extend(resultados_bestiario["metadatas"][:2])

    # 4. Combinar: primero los relevantes, luego el resto
    docs_final = docs_keyword + documentos
    metas_final = metas_keyword + metadatos

    # 5. Quitar duplicados manteniendo orden
    seen = set()
    docs_unique = []
    metas_unique = []

    for d, m in zip(docs_final, metas_final):
        h = m["hash"]
        if h not in seen:
            seen.add(h)
            docs_unique.append(d)
            metas_unique.append(m)

    return docs_unique[:n_resultados], metas_unique[:n_resultados]



def construir_historial_texto(session_id: str) -> str:
    historial = HISTORIAL.get(session_id, [])
    lineas = []
    for turno in historial:
        rol = "Usuario" if turno["rol"] == "user" else "Asistente"
        lineas.append(f"{rol}: {turno['contenido']}")
    return "\n".join(lineas)


def construir_mensajes(contexto: str, pregunta: str, session_id: str):
    historial_texto = construir_historial_texto(session_id)

    system_prompt = (
        "Eres un asistente experto en Dragones y Mazmorras que responde "
        "EXCLUSIVAMENTE usando el contexto proporcionado.\n"
        "Si el contexto no contiene información relevante para la pregunta, "
        "responde exactamente: \"No tengo información sobre eso\".\n"
        "No inventes datos. No uses conocimiento externo."
    )

    user_content = (
        f"Contexto:\n{contexto}\n\n"
        f"Historial de la conversación:\n{historial_texto}\n\n"
        f"Pregunta actual del usuario:\n{pregunta}\n\n"
        "Responde de forma clara y concisa, citando solo lo que se deduce del contexto."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    return messages


def llamar_llm(messages):
    respuesta = client.chat.completions.create(
        model="local-model",  # aquí pones el nombre del modelo que tengas cargado en LM Studio
        messages=messages,
        temperature=0.2,
        extra_body={"disable_chain_of_thought": True}
    )
    return respuesta.choices[0].message.content.strip()


def chat(pregunta: str, session_id: str) -> dict:
    # 1. Recuperar fragmentos relevantes
    documentos, metadatos = recuperar_fragmentos(pregunta, n_resultados=5)

    if not documentos:
        respuesta = "No tengo información sobre eso"
        # actualizar historial
        HISTORIAL.setdefault(session_id, []).append({"rol": "user", "contenido": pregunta})
        HISTORIAL[session_id].append({"rol": "assistant", "contenido": respuesta})
        return {
            "respuesta": respuesta,
            "fuentes": [],
            "session_id": session_id,
            "fragmentos_usados": 0
        }

    # Construir contexto concatenando los fragmentos
    contexto = ""
    fuentes = set()
    for doc, meta in zip(documentos, metadatos):
        contexto += f"[{meta['filename']} - chunk {meta['chunk_id']}]\n{doc}\n\n"
        fuentes.add(meta["filename"])

    # 2. Construir mensajes para el LLM
    messages = construir_mensajes(contexto, pregunta, session_id)

    # 3. Llamar al LLM (LM Studio)
    respuesta_llm = llamar_llm(messages)

    # 4. Actualizar historial
    HISTORIAL.setdefault(session_id, []).append({"rol": "user", "contenido": pregunta})
    HISTORIAL[session_id].append({"rol": "assistant", "contenido": respuesta_llm})

    return {
        "respuesta": respuesta_llm,
        "fuentes": list(fuentes),
        "session_id": session_id,
        "fragmentos_usados": len(documentos)
    }


def get_history(session_id: str):
    return HISTORIAL.get(session_id, [])


def listar_documentos():
    res = collection.get()
    filenames = set()
    for meta in res.get("metadatas", []):
        if meta and "filename" in meta:
            filenames.add(meta["filename"])
    return sorted(list(filenames))
