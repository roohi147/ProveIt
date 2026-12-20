import {
  AskRequestOptions,
  AskResult,
  LocalServerHandshake,
  LocalStatusResponse,
  ReviewArtifact,
  ReviewRequestOptions,
} from "./types";

export interface SseEvent {
  event: string;
  data: string;
}

/**
 * Parse a UTF-8 SSE stream chunk buffer into discrete events plus unparsed remainder.
 */
export function parseSseChunk(buffer: string): { events: SseEvent[]; remainder: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: SseEvent[] = [];

  for (const block of blocks) {
    if (!block.trim()) {
      continue;
    }
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice("event:".length).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trimStart());
      }
    }
    if (dataLines.length > 0) {
      events.push({ event: eventName, data: dataLines.join("\n") });
    }
  }
  return { events, remainder };
}

/**
 * Build loopback base URL enforcing 127.0.0.1 / ::1 / localhost only.
 */
export function buildLoopbackUrl(handshake: LocalServerHandshake, path: string): string {
  const host = handshake.host.trim().toLowerCase();
  if (host !== "127.0.0.1" && host !== "localhost" && host !== "::1") {
    throw new Error(`Refusing non-loopback host: ${handshake.host}`);
  }
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  return `http://${handshake.host}:${handshake.port}${cleanPath}`;
}

/**
 * HTTP + SSE client talking to `proveit serve` over 127.0.0.1 with Bearer token auth.
 */
export class ProveItClient {
  constructor(private readonly handshake: LocalServerHandshake) {}

  private authHeaders(extra?: Record<string, string>): Record<string, string> {
    return {
      Authorization: `Bearer ${this.handshake.token}`,
      "Content-Type": "application/json",
      ...(extra ?? {}),
    };
  }

  async status(): Promise<LocalStatusResponse> {
    const resp = await fetch(buildLoopbackUrl(this.handshake, "/v1/status"), {
      method: "GET",
      headers: this.authHeaders(),
    });
    if (!resp.ok) {
      throw new Error(`ProveIt status failed (${resp.status}): ${await resp.text()}`);
    }
    return (await resp.json()) as LocalStatusResponse;
  }

  async reindex(rev = "HEAD", hashEmbed = false): Promise<LocalStatusResponse> {
    const resp = await fetch(buildLoopbackUrl(this.handshake, "/v1/index"), {
      method: "POST",
      headers: this.authHeaders(),
      body: JSON.stringify({ rev, hash_embed: hashEmbed }),
    });
    if (!resp.ok) {
      throw new Error(`ProveIt reindex failed (${resp.status}): ${await resp.text()}`);
    }
    return (await resp.json()) as LocalStatusResponse;
  }

  async askStream(
    opts: AskRequestOptions,
    onStage?: (stage: string) => void
  ): Promise<AskResult> {
    const resp = await fetch(buildLoopbackUrl(this.handshake, "/v1/ask/stream"), {
      method: "POST",
      headers: this.authHeaders({ Accept: "text/event-stream" }),
      body: JSON.stringify(opts),
    });
    if (!resp.ok) {
      throw new Error(`ProveIt ask failed (${resp.status}): ${await resp.text()}`);
    }
    if (!resp.body) {
      throw new Error("ProveIt ask stream returned empty response body");
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    let finalResult: AskResult | undefined;

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buf += decoder.decode(value, { stream: true });
      const parsed = parseSseChunk(buf);
      buf = parsed.remainder;
      for (const ev of parsed.events) {
        if (ev.event === "stage" && onStage) {
          const obj = JSON.parse(ev.data) as { stage?: string };
          if (obj.stage) {
            onStage(obj.stage);
          }
        } else if (ev.event === "result") {
          finalResult = JSON.parse(ev.data) as AskResult;
        }
      }
    }

    if (buf.trim()) {
      const trailing = parseSseChunk(buf + "\n\n");
      for (const ev of trailing.events) {
        if (ev.event === "result") {
          finalResult = JSON.parse(ev.data) as AskResult;
        }
      }
    }

    if (!finalResult) {
      throw new Error("ProveIt ask stream completed without final result event");
    }
    return finalResult;
  }

  async review(opts: ReviewRequestOptions): Promise<ReviewArtifact> {
    const resp = await fetch(buildLoopbackUrl(this.handshake, "/v1/review"), {
      method: "POST",
      headers: this.authHeaders(),
      body: JSON.stringify(opts),
    });
    if (!resp.ok) {
      throw new Error(`ProveIt review failed (${resp.status}): ${await resp.text()}`);
    }
    return (await resp.json()) as ReviewArtifact;
  }
}
