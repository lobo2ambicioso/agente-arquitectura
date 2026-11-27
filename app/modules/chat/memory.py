"""Memoria corta por chat: últimas N interacciones, en memoria del proceso (se pierde al reiniciar)."""

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Interaccion:
    pregunta: str
    respuesta: str


class MemoriaChat:
    """chat_id -> últimas `por_chat` interacciones. Como mucho `max_chats` chats (se olvida el menos reciente)."""

    def __init__(self, por_chat: int = 3, max_chats: int = 1000) -> None:
        self._por_chat = por_chat
        self._max_chats = max_chats
        self._chats: OrderedDict[str, deque[Interaccion]] = OrderedDict()
        self._lock = threading.Lock()

    def historial(self, chat_id: str) -> list[Interaccion]:
        """De la más antigua a la más reciente."""
        with self._lock:
            return list(self._chats.get(chat_id, ()))

    def agregar(self, chat_id: str, pregunta: str, respuesta: str) -> None:
        with self._lock:
            if chat_id not in self._chats:
                self._chats[chat_id] = deque(maxlen=self._por_chat)
            self._chats.move_to_end(chat_id)
            self._chats[chat_id].append(Interaccion(pregunta, respuesta))
            while len(self._chats) > self._max_chats:
                self._chats.popitem(last=False)

    def borrar(self, chat_id: str) -> None:
        with self._lock:
            self._chats.pop(chat_id, None)
