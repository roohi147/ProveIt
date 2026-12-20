import * as path from "node:path";
import * as vscode from "vscode";
import { LocalServerManager } from "./serverManager";
import { AskResult, Citation } from "./types";

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function getNonce(): string {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  let out = "";
  for (let i = 0; i < 24; i++) {
    out += chars.charAt(Math.floor(Math.random() * chars.length));
  }
  return out;
}

export async function openCitationLocation(
  workspaceRoot: string,
  citation: Pick<Citation, "file" | "start_line" | "end_line">
): Promise<void> {
  const fullPath = path.isAbsolute(citation.file)
    ? citation.file
    : path.join(workspaceRoot, citation.file);
  const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(fullPath));
  const start = Math.max(0, citation.start_line - 1);
  const end = Math.max(start, citation.end_line - 1);
  const range = new vscode.Range(start, 0, end, doc.lineAt(Math.min(end, doc.lineCount - 1)).text.length);
  const editor = await vscode.window.showTextDocument(doc, { selection: range });
  editor.revealRange(range, vscode.TextEditorRevealType.InCenter);
}

/**
 * Sidebar chat ("Ask ProveIt") with streaming stage status, evidence badges, and clickable citations.
 */
export class AskViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "proveit.askView";
  private view: vscode.WebviewView | undefined;

  constructor(
    private readonly serverManager: LocalServerManager,
    private readonly getWorkspaceRoot: () => string | undefined,
    private readonly getApiKey: (provider: string) => Promise<string | undefined>,
    private readonly onIndexStatus?: (state: string, chunks?: number) => void
  ) {}

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = { enableScripts: true };
    webviewView.webview.html = this.renderHtml(webviewView.webview);

    webviewView.webview.onDidReceiveMessage(async (msg: Record<string, unknown>) => {
      const ws = this.getWorkspaceRoot();
      if (!ws) {
        this.postError("Open a git repository workspace to ask ProveIt.");
        return;
      }
      if (msg.type === "openCitation") {
        await openCitationLocation(ws, {
          file: String(msg.file ?? ""),
          start_line: Number(msg.startLine ?? 1),
          end_line: Number(msg.endLine ?? 1),
        });
        return;
      }
      if (msg.type === "ask") {
        await this.askQuestion(String(msg.question ?? ""));
      }
    });
  }

  async askQuestion(rawQuestion: string): Promise<void> {
    const question = rawQuestion.trim();
    if (!question) {
      return;
    }
    const ws = this.getWorkspaceRoot();
    if (!ws) {
      this.postError("Open a git repository workspace to ask ProveIt.");
      return;
    }

    const cfg = vscode.workspace.getConfiguration("proveit");
    const provider = cfg.get<string>("provider", "gemini");
    const fastModel = cfg.get<string>("fastModel", "").trim() || undefined;
    const strongModel = cfg.get<string>("strongModel", "").trim() || undefined;
    const localOnly = cfg.get<boolean>("localOnly", false);
    const hashEmbed = cfg.get<boolean>("hashEmbed", false);
    const apiKey = await this.getApiKey(provider);

    try {
      this.postStage("starting server");
      const client = await this.serverManager.getClient(ws);
      const result: AskResult = await client.askStream(
        {
          question,
          provider,
          fast_model: fastModel,
          strong_model: strongModel,
          api_key: apiKey,
          local_only: localOnly,
          hash_embed: hashEmbed,
        },
        (stage) => {
          this.postStage(stage);
          if (stage === "indexing" && this.onIndexStatus) {
            this.onIndexStatus("indexing");
          }
        }
      );
      if (this.onIndexStatus) {
        const st = await client.status();
        this.onIndexStatus(st.indexing_state, st.indexed_chunks);
      }
      void this.view?.webview.postMessage({ type: "result", result });
    } catch (err) {
      this.postError(err instanceof Error ? err.message : String(err));
    }
  }

  private postStage(stage: string): void {
    void this.view?.webview.postMessage({ type: "stage", stage });
  }

  private postError(message: string): void {
    void this.view?.webview.postMessage({ type: "error", message });
  }

  private renderHtml(webview: vscode.Webview): string {
    const nonce = getNonce();
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${escapeHtml(
      webview.cspSource
    )} 'unsafe-inline'; script-src 'nonce-${nonce}';" />
<style>
  body { font-family: var(--vscode-font-family); padding: 10px; color: var(--vscode-foreground); }
  textarea { width: 100%; box-sizing: border-box; min-height: 60px; background: var(--vscode-input-background); color: var(--vscode-input-foreground); border: 1px solid var(--vscode-input-border); padding: 6px; }
  button { margin-top: 6px; padding: 5px 12px; background: var(--vscode-button-background); color: var(--vscode-button-foreground); border: none; cursor: pointer; }
  .badge { font-size: 11px; font-weight: 600; padding: 2px 6px; border-radius: 4px; margin-right: 6px; }
  .PROVEN { background: #1e6b3a; color: #fff; }
  .CONFIRMED { background: #1f5c99; color: #fff; }
  .UNVERIFIED { background: #666; color: #fff; }
  .cit { display: inline-block; margin: 2px 4px 2px 0; font-family: monospace; text-decoration: underline; cursor: pointer; color: var(--vscode-textLink-foreground); }
  .exec { border-left: 3px solid #2ea043; padding: 6px 8px; margin: 8px 0; background: var(--vscode-textBlockQuote-background); }
  pre { white-space: pre-wrap; font-size: 12px; }
</style>
</head>
<body>
  <textarea id="q" placeholder="Ask about this repository (e.g., Where is auth handled?)"></textarea>
  <button id="askBtn">Ask ProveIt</button>
  <div id="status" style="margin:8px 0;font-size:12px;opacity:0.8;"></div>
  <div id="output"></div>
<script nonce="${nonce}">
  const vscode = acquireVsCodeApi();
  const qEl = document.getElementById('q');
  const statusEl = document.getElementById('status');
  const outEl = document.getElementById('output');

  document.getElementById('askBtn').addEventListener('click', () => {
    const question = qEl.value.trim();
    if (!question) return;
    outEl.textContent = '';
    vscode.postMessage({ type: 'ask', question });
  });

  window.addEventListener('message', (ev) => {
    const msg = ev.data;
    if (msg.type === 'stage') {
      statusEl.textContent = 'Stage: ' + msg.stage;
    } else if (msg.type === 'error') {
      statusEl.textContent = '';
      outEl.textContent = 'Error: ' + msg.message;
    } else if (msg.type === 'result') {
      statusEl.textContent = 'Done (' + msg.result.claims_verified_count + '/' + msg.result.claims_total_count + ' claims verified)';
      renderResult(msg.result);
    }
  });

  function renderResult(r) {
    outEl.innerHTML = '';
    if (r.abstained) {
      const p = document.createElement('p');
      p.textContent = "Couldn't find sufficient verified evidence in this codebase.";
      outEl.appendChild(p);
      if (r.searched_for && r.searched_for.length) {
        const h = document.createElement('h4');
        h.textContent = 'What I searched';
        outEl.appendChild(h);
        const ul = document.createElement('ul');
        for (const s of r.searched_for) {
          const li = document.createElement('li');
          li.textContent = s;
          ul.appendChild(li);
        }
        outEl.appendChild(ul);
      }
    } else {
      const md = document.createElement('pre');
      md.textContent = r.answer_markdown;
      outEl.appendChild(md);
    }

    for (const c of (r.claims || [])) {
      const row = document.createElement('div');
      row.style.margin = '6px 0';
      const b = document.createElement('span');
      b.className = 'badge ' + c.evidence_level;
      b.textContent = c.evidence_level;
      row.appendChild(b);
      const t = document.createElement('span');
      t.textContent = c.text + ' ';
      row.appendChild(t);
      for (const cit of (c.citations || [])) {
        if (!cit.verified_deterministic) continue;
        const a = document.createElement('span');
        a.className = 'cit';
        a.textContent = cit.file + ':' + cit.start_line + '-' + cit.end_line;
        a.addEventListener('click', () => {
          vscode.postMessage({ type: 'openCitation', file: cit.file, startLine: cit.start_line, endLine: cit.end_line });
        });
        row.appendChild(a);
      }
      outEl.appendChild(row);
    }

    for (const chk of (r.executed_checks || [])) {
      if (!chk.verified_by_execution) continue;
      const box = document.createElement('div');
      box.className = 'exec';
      box.innerHTML = '<strong>Verified by execution</strong>';
      const pre = document.createElement('pre');
      pre.textContent = chk.snippet + '\\n--- stdout ---\\n' + chk.stdout;
      box.appendChild(pre);
      outEl.appendChild(box);
    }
  }
</script>
</body>
</html>`;
  }
}
