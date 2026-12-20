import test from "node:test";
import assert from "node:assert/strict";
import { buildLoopbackUrl, parseSseChunk } from "../client";
import { parseHandshakeLine } from "../handshake";

test("parseSseChunk decodes multi-event stream buffers and preserves remainder", () => {
  const chunk1 = 'event: stage\ndata: {"stage":"indexing"}\n\nevent: res';
  const r1 = parseSseChunk(chunk1);
  assert.equal(r1.events.length, 1);
  assert.equal(r1.events[0]?.event, "stage");
  assert.equal(r1.events[0]?.data, '{"stage":"indexing"}');
  assert.equal(r1.remainder, "event: res");

  const chunk2 = r1.remainder + 'ult\ndata: {"run_id":"abc","claims_verified_count":2}\n\n';
  const r2 = parseSseChunk(chunk2);
  assert.equal(r2.events.length, 1);
  assert.equal(r2.events[0]?.event, "result");
  assert.match(r2.events[0]?.data ?? "", /"run_id":"abc"/);
});

test("buildLoopbackUrl allows 127.0.0.1 and rejects external hosts", () => {
  const url = buildLoopbackUrl({ host: "127.0.0.1", port: 51234, token: "abc" }, "/v1/ask");
  assert.equal(url, "http://127.0.0.1:51234/v1/ask");

  assert.throws(
    () => buildLoopbackUrl({ host: "0.0.0.0", port: 51234, token: "abc" }, "/v1/ask"),
    /Refusing non-loopback host/
  );
  assert.throws(
    () => buildLoopbackUrl({ host: "evil.example.com", port: 443, token: "abc" }, "/v1/ask"),
    /Refusing non-loopback host/
  );
});

test("parseHandshakeLine extracts JSON handshake from proveit serve stdout", () => {
  assert.equal(parseHandshakeLine("debug line ignored"), null);
  const hs = parseHandshakeLine('{"host":"127.0.0.1","port":4455,"token":"tok123"}');
  assert.deepEqual(hs, { host: "127.0.0.1", port: 4455, token: "tok123" });
});
