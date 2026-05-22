import os
import chromadb
from sentence_transformers import SentenceTransformer
import hashlib


RUTA_DOCS = "docs/"
TAM_CHUNK = 500  # tamaño de cada fragmento de texto

print("Cargando modelo de embeddings...")
modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Conectando a ChromaDB...")
chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_or_create_collection(name="documentos")


def leer_documentos():
    docs = []
    for filename in os.listdir(RUTA_DOCS):
        if filename.endswith(".txt"):
            with open(os.path.join(RUTA_DOCS, filename), "r", encoding="utf-8") as f:
                contenido = f.read()
                docs.append((filename, contenido))
    return docs


def chunk_text(texto, size=500):
    parrafos = texto.split("\n\n")  # separa por párrafos
    chunks = []
    actual = ""

    for p in parrafos:
        if len(actual) + len(p) < size:
            actual += p + "\n\n"
        else:
            chunks.append(actual.strip())
            actual = p + "\n\n"

    if actual:
        chunks.append(actual.strip())

    return chunks



def hash_texto(texto):
    return hashlib.md5(texto.encode()).hexdigest()


print("Leyendo documentos de la carpeta docs/...")
documentos = leer_documentos()

print("Indexando en ChromaDB...")
total_tokens = 0

for filename, contenido in documentos:
    chunks = chunk_text(contenido)

    for i, chunk in enumerate(chunks):
        chunk_id = f"{filename}_chunk_{i}"
        h = hash_texto(chunk)

        existente = collection.get(ids=[chunk_id])
        if existente["ids"]:
            if existente["metadatas"][0].get("hash") == h:
                # sin cambios, lo saltamos
                continue
            else:
                # ha cambiado, lo borramos y reindexamos
                collection.delete(ids=[chunk_id])

        embedding = modelo.encode(chunk).tolist()

        collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[chunk],
            metadatas=[{
                "filename": filename,
                "chunk_id": i,
                "hash": h
            }]
        )

        # conteo de tokens aproximado
        palabras = len(chunk.split())
        total_tokens += int(palabras / 0.75)

print("Indexación completada.")

coste_estimado = total_tokens * 0.000001  # coste ficticio
print("\n===== Estadísticas =====")
print(f"Documentos indexados: {len(documentos)}")
print(f"Tokens procesados (aprox): {total_tokens}")
print(f"Coste estimado: {coste_estimado:.6f} €")
