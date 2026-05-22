# 🐉 Chatbot RAG sobre documentos propios — Dragones y Mazmorras (Similar a D&D 5e)

Este proyecto implementa un **chatbot con RAG (Retrieval Augmented Generation)** capaz de responder preguntas basadas **exclusivamente** en un conjunto de documentos locales relacionados con Dragones y Mazmorras 5ª edición.

El sistema:

- Indexa documentos `.txt` mediante embeddings
- Recupera los fragmentos más relevantes
- Construye un prompt con contexto
- Llama a un modelo local en **LM Studio**
- Mantiene historial por sesión
- Incluye medidas básicas de privacidad y rate limiting

---

## 📁 Estructura del proyecto

docs/                 ← documentos fuente (.txt)
db/                   ← base de datos ChromaDB (se crea automáticamente)
indexer.py            ← indexa los documentos en ChromaDB
chatbot.py            ← lógica RAG + conexión con LM Studio
api.py                ← API FastAPI con endpoints /chat, /history y /documentos
requirements.txt      ← dependencias del proyecto
README.md             ← este archivo

## 1. Instalación del entorno
🔹 Crear entorno virtual
python -m venv venv
source venv/bin/activate   # Linux/Mac
source venv/Scripts/activate      # Windows

🔹 Instalar dependencias
pip install -r requirements.txt

Si no tienes requirements.txt, instala manualmente:
pip install fastapi uvicorn openai chromadb python-dotenv tiktoken sentence-transformers

## 📚 2. Preparar los documentos
Crea una carpeta: docs/

Y coloca dentro al menos 5 archivos .txt.
Ejemplo:

Código
docs/
 ├── reglas_basicas_aventura.txt
 ├── bestiario_basico.txt
 ├── magia_y_hechizos.txt
 ├── ciudades_y_lugares.txt
 └── clases_y_personajes.txt

 ## 3. Indexar los documentos
Antes de usar el chatbot, debes generar los embeddings y almacenarlos en ChromaDB.
Ejecuta: python indexer.py

## 4. Configurar LM Studio
El chatbot usa un modelo local compatible con la API de OpenAI.
- Abre LM Studio
- Carga un modelo (ej.: qwen/qwen3.5-9b, Llama 3 Instruct, Mistral Instruct)
- Ve a Developer → Local Server
- Pulsa Start Server

Debes ver algo como: Server running at http://localhost:1234/v1

## Ejecutar la API

Lanza FastAPI: uvicorn api:app --reload

Abre en el navegador:

👉 http://localhost:8000/docs

Ahí podrás probar:

POST /chat
Envía una pregunta y un session_id.

Ejemplo:

json
{
  "pregunta": "¿Qué criaturas aparecen en el bestiario?",
  "session_id": "sesion1"
}
GET /chat/history/{session_id}
Devuelve el historial de la conversación.

GET /documentos
Lista los documentos indexados.

## 6. Medidas de privacidad implementadas
Rate limiting: máximo 10 peticiones por minuto por IP

Validación de input: longitud máxima de pregunta = 500 caracteres

Advertencia de privacidad si la pregunta contiene:

emails

frases como “mi nombre es”

Logging básico sin almacenar contenido de los documentos

## 7. Flujo completo recomendado
bash
- 1. Activar entorno virtual
source venv/bin/activate

- 2. Indexar documentos
python indexer.py

- 3. Arrancar LM Studio en modo servidor
(Developer → Local Server → Start Server)

- 4. Ejecutar la API
uvicorn api:app --reload