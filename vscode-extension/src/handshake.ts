import { LocalServerHandshake } from "./types";

/**
 * Parse a JSON handshake line printed by `proveit serve` on stdout.
 */
export function parseHandshakeLine(line: string): LocalServerHandshake | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{")) {
    return null;
  }
  try {
    const parsed = JSON.parse(trimmed) as Partial<LocalServerHandshake>;
    if (
      typeof parsed.host === "string" &&
      typeof parsed.port === "number" &&
      typeof parsed.token === "string"
    ) {
      return { host: parsed.host, port: parsed.port, token: parsed.token };
    }
  } catch {
    return null;
  }
  return null;
}
