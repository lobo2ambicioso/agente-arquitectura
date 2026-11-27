# n8n: adaptador de canal Telegram

n8n recibe los mensajes de Telegram, llama a la API del agente por HTTP y devuelve la respuesta.
La API no conoce Telegram (ver ADR-004).

## Flujo principal

```
Telegram Trigger  ->  Send Chat Action (typing)  ->  HTTP Request (POST /chat)  ->  Telegram Send Message
```

1. **Telegram Trigger**: evento `message`. Credencial con `TELEGRAM_BOT_TOKEN`.
2. **Telegram, Send Chat Action**: `chatId = {{$json.message.chat.id}}`, acción `typing`.
3. **HTTP Request**
   - Método: `POST`
   - URL: `http://agente:8000/chat`
   - Body (JSON):
     ```json
     {
       "chat_id": "{{ $('Telegram Trigger').item.json.message.chat.id }}",
       "texto": "{{ $('Telegram Trigger').item.json.message.text }}"
     }
     ```
   - Timeout recomendado: 60 s.
4. **Telegram, Send Message**: `chatId` del trigger, `text = {{$json.respuesta}}` (se pueden añadir las `fuentes`).

## Flujo de errores

```
Error Trigger  ->  Telegram Send Message (mensaje genérico de error al usuario / al administrador)
```

Configura este workflow como *Error Workflow* en los ajustes del flujo principal.

## Notas

- El webhook de Telegram necesita HTTPS: Caddy publica n8n en `https://$DOMAIN`.
- Exporta los workflows a esta carpeta (`*.json`) sin credenciales.
