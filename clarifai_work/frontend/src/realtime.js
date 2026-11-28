
export function connectChat(chatId, onMessage, onStatus) {
  const token = localStorage.getItem('clarifai_token');
  const base = import.meta.env.VITE_WS_URL || (import.meta.env.DEV
    ? 'ws://127.0.0.1:8000'
    : `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}`);

  const ws = new WebSocket(
    `${base}/ws/chats/${chatId}?token=${encodeURIComponent(token)}`
  );

  ws.onopen = () => onStatus?.('connected');
  ws.onclose = () => onStatus?.('disconnected');
  ws.onerror = () => onStatus?.('error');
  ws.onmessage = e => {
    try { onMessage(JSON.parse(e.data)); } catch {}
  };

  return ws;
}

export function connectDirectChat(chatId, onMessage, onStatus) {
  const token = localStorage.getItem('clarifai_token');
  const base = import.meta.env.VITE_WS_URL || (import.meta.env.DEV
    ? 'ws://127.0.0.1:8000'
    : `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}`);

  const ws = new WebSocket(
    `${base}/ws/direct-chats/${chatId}?token=${encodeURIComponent(token)}`
  );

  ws.onopen = () => onStatus?.('connected');
  ws.onclose = () => onStatus?.('disconnected');
  ws.onerror = () => onStatus?.('error');
  ws.onmessage = e => {
    try { onMessage(JSON.parse(e.data)); } catch {}
  };

  return ws;
}
