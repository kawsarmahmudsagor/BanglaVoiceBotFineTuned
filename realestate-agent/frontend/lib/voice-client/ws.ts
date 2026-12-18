import type { ClientCommand, ServerEvent } from './protocol';

/** The client must send {"type":"ping"} this often or the server times the call out. */
export const HEARTBEAT_MS = 10_000;

/** `/voice/ws?ticket=` on this origin (next.config.ts rewrites /voice/* to the voice service). */
export function socketUrl(ticket: string): string {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/voice/ws?ticket=${encodeURIComponent(ticket)}`;
}

export interface SocketHandlers {
  onEvent(e: ServerEvent): void;
  onAudio(buf: ArrayBuffer): void;
  onOpen(): void;
  onClose(code: number): void;
}

/**
 * One call's WebSocket: JSON events + binary PCM, a ping every HEARTBEAT_MS while open. It does not
 * reconnect: the voice service accepts a ticket once (it remembers the ticket's jti), so a new
 * call needs a new ticket.
 */
export class VoiceSocket {
  private readonly ws: WebSocket;
  private heartbeat: ReturnType<typeof setInterval> | undefined;

  constructor(url: string, handlers: SocketHandlers) {
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;
    ws.onopen = () => {
      this.heartbeat = setInterval(() => this.send({ type: 'ping' }), HEARTBEAT_MS);
      handlers.onOpen();
    };
    ws.onmessage = (e: MessageEvent) => {
      if (typeof e.data === 'string') {
        try {
          handlers.onEvent(JSON.parse(e.data) as ServerEvent);
        } catch {
          // ignore malformed frames
        }
      } else {
        handlers.onAudio(e.data as ArrayBuffer);
      }
    };
    ws.onclose = (e: CloseEvent) => {
      clearInterval(this.heartbeat);
      handlers.onClose(e.code);
    };
  }

  private get open(): boolean {
    return this.ws.readyState === WebSocket.OPEN;
  }

  send(cmd: ClientCommand): void {
    if (this.open) this.ws.send(JSON.stringify(cmd));
  }

  sendAudio(pcm: Int16Array): void {
    if (this.open) this.ws.send(pcm);
  }

  close(): void {
    clearInterval(this.heartbeat);
    this.ws.onclose = null;
    this.ws.close();
  }
}
