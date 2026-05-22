import time
import re
from typing import List, Optional

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import chatbot  # importamos las funciones de chatbot.py

app = FastAPI(
    title="Chatbot RAG D&D",
    description="API de chatbot con RAG sobre documentos propios de Dragones y Mazmorras.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # en producción lo limitarías
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Rate limiting básico (10 peticiones / minuto / IP) =====

RATE_LIMIT_VENTANA = 60  # segundos
RATE_LIMIT_MAX = 10
PETICIONES_POR_IP = {}  # {ip: [timestamps]}


def check_rate_limit(request: Request):
    ip = request.client.host
    ahora = time.time()
    timestamps = PETICIONES_POR_IP.get(ip, [])

    # nos quedamos solo con las peticiones de los últimos 60s
    timestamps = [t for t in timestamps if ahora - t < RATE_LIMIT_VENTANA]

    if len(timestamps) >= RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=429,
            detail="Has superado el límite de 10 peticiones por minuto."
        )

    timestamps.append(ahora)
    PETICIONES_POR_IP[ip] = timestamps


# ===== Modelos de entrada/salida =====

class ChatRequest(BaseModel):
    pregunta: str = Field(..., max_length=500, description="Pregunta del usuario (máx 500 caracteres)")
    session_id: str = Field(..., description="Identificador de la sesión de chat")


class ChatResponse(BaseModel):
    respuesta: str
    fuentes: List[str]
    session_id: str
    fragmentos_usados: int
    advertencia_privacidad: Optional[str] = None


# ===== Detección simple de datos personales =====

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def contiene_datos_personales(texto: str) -> bool:
    if EMAIL_REGEX.search(texto):
        return True
    # muy simple: si el usuario dice "mi nombre es"
    if "mi nombre es" in texto.lower():
        return True
    return False


# ===== Endpoints =====

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest, request: Request, _: None = Depends(check_rate_limit)):
    pregunta = body.pregunta.strip()
    session_id = body.session_id.strip()

    if not pregunta:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    advertencia = None
    if contiene_datos_personales(pregunta):
        advertencia = (
            "La pregunta parece contener datos personales (por ejemplo, nombre o email). "
            "Evita compartir información sensible si no es necesario."
        )

    resultado = chatbot.chat(pregunta=pregunta, session_id=session_id)

    return ChatResponse(
        respuesta=resultado["respuesta"],
        fuentes=resultado["fuentes"],
        session_id=resultado["session_id"],
        fragmentos_usados=resultado["fragmentos_usados"],
        advertencia_privacidad=advertencia
    )


@app.get("/chat/history/{session_id}")
def get_history_endpoint(session_id: str):
    return {
        "session_id": session_id,
        "historial": chatbot.get_history(session_id)
    }


@app.get("/documentos")
def documentos_endpoint():
    docs = chatbot.listar_documentos()
    return {
        "total": len(docs),
        "documentos": docs
    }
