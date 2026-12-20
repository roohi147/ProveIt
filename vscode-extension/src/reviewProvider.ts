import * as path from "node:path";
import * as vscode from "vscode";
import { LocalServerManager } from "./serverManager";
import { ReviewArtifact, ReviewFinding } from "./types";

export function findingToSeverity(finding: ReviewFinding): vscode.DiagnosticSeverity {
  if (finding.evidence_level === "PROVEN") {
    return vscode.DiagnosticSeverity.Error;
  }
  if (finding.severity === "critical" || finding.severity === "high") {
    return finding.evidence_level === "CONFIRMED"
      ? vscode.DiagnosticSeverity.Error
      : vscode.DiagnosticSeverity.Warning;
  }
  if (finding.evidence_level === "CONFIRMED") {
    return vscode.DiagnosticSeverity.Warning;
  }
  return vscode.DiagnosticSeverity.Information;
}

export function groupFindingsByFile(
  workspaceRoot: string,
  findings: ReviewFinding[]
): Map<string, ReviewFinding[]> {
  const map = new Map<string, ReviewFinding[]>();
  for (const f of findings) {
    const abs = path.isAbsolute(f.file) ? f.file : path.join(workspaceRoot, f.file);
    const arr = map.get(abs) ?? [];
    arr.push(f);
    map.set(abs, arr);
  }
  return map;
}

/**
 * Publishes "ProveIt: Review my changes" findings into the Problems panel & inline decorations.
 */
export class ReviewDiagnosticsController implements vscode.Disposable {
  private readonly diagnostics = vscode.languages.createDiagnosticCollection("proveit");
  private readonly provenDecor = vscode.window.createTextEditorDecorationType({
    backgroundColor: "rgba(229, 83, 75, 0.16)",
    isWholeLine: true,
    after: { contentText: "  [PROVEN]", color: "#e5534b" },
  });
  private readonly confirmedDecor = vscode.window.createTextEditorDecorationType({
    backgroundColor: "rgba(47, 129, 247, 0.12)",
    isWholeLine: true,
    after: { contentText: "  [CONFIRMED]", color: "#2f81f7" },
  });

  private findingsByFile = new Map<string, ReviewFinding[]>();

  constructor(
    private readonly serverManager: LocalServerManager,
    private readonly getWorkspaceRoot: () => string | undefined,
    private readonly getApiKey: (provider: string) => Promise<string | undefined>
  ) {}

  clear(): void {
    this.diagnostics.clear();
    this.findingsByFile.clear();
    for (const editor of vscode.window.visibleTextEditors) {
      editor.setDecorations(this.provenDecor, []);
      editor.setDecorations(this.confirmedDecor, []);
    }
  }

  refreshEditorDecorations(editor: vscode.TextEditor | undefined): void {
    if (!editor) {
      return;
    }
    const items = this.findingsByFile.get(editor.document.uri.fsPath) ?? [];
    const provenRanges: vscode.DecorationOptions[] = [];
    const confirmedRanges: vscode.DecorationOptions[] = [];

    for (const f of items) {
      const start = Math.max(0, f.start_line - 1);
      const end = Math.max(start, f.end_line - 1);
      const range = new vscode.Range(start, 0, end, 0);
      const opt: vscode.DecorationOptions = {
        range,
        hoverMessage: `**[${f.evidence_level}] ${f.title}**\n\n${f.summary}`,
      };
      if (f.evidence_level === "PROVEN") {
        provenRanges.push(opt);
      } else if (f.evidence_level === "CONFIRMED") {
        confirmedRanges.push(opt);
      }
    }

    editor.setDecorations(this.provenDecor, provenRanges);
    editor.setDecorations(this.confirmedDecor, confirmedRanges);
  }

  async reviewMyChanges(): Promise<ReviewArtifact | undefined> {
    const ws = this.getWorkspaceRoot();
    if (!ws) {
      void vscode.window.showErrorMessage("Open a git repository workspace to run ProveIt review.");
      return undefined;
    }

    const cfg = vscode.workspace.getConfiguration("proveit");
    const defaultBase = cfg.get<string>("baseRef", "HEAD");
    const chosen = await vscode.window.showQuickPick([defaultBase, "HEAD", "main", "origin/main"], {
      placeHolder: "Select base git ref to compare working-tree/staged changes against",
    });
    if (!chosen) {
      return undefined;
    }

    const provider = cfg.get<string>("provider", "gemini");
    const apiKey = await this.getApiKey(provider);

    return vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `ProveIt: Reviewing changes vs ${chosen}...`,
        cancellable: false,
      },
      async () => {
        const client = await this.serverManager.getClient(ws);
        const artifact = await client.review({
          base_ref: chosen,
          include_uncommitted: true,
          provider,
          fast_model: cfg.get<string>("fastModel", "").trim() || undefined,
          strong_model: cfg.get<string>("strongModel", "").trim() || undefined,
          api_key: apiKey,
          local_only: cfg.get<boolean>("localOnly", false),
          hash_embed: cfg.get<boolean>("hashEmbed", false),
        });
        this.publishArtifact(ws, artifact);
        return artifact;
      }
    );
  }

  publishArtifact(workspaceRoot: string, artifact: ReviewArtifact): void {
    this.clear();
    const visible = [
      ...artifact.policy.inline_findings,
      ...artifact.policy.summary_only_findings,
    ];
    this.findingsByFile = groupFindingsByFile(workspaceRoot, visible);

    for (const [absPath, items] of this.findingsByFile.entries()) {
      const diags = items.map((f) => {
        const start = Math.max(0, f.start_line - 1);
        const end = Math.max(start, f.end_line - 1);
        const diag = new vscode.Diagnostic(
          new vscode.Range(start, 0, end, 100),
          `[${f.evidence_level}] ${f.title}: ${f.summary}`,
          findingToSeverity(f)
        );
        diag.source = "ProveIt";
        diag.code = f.static_rule_id ?? f.category;
        return diag;
      });
      this.diagnostics.set(vscode.Uri.file(absPath), diags);
    }

    for (const editor of vscode.window.visibleTextEditors) {
      this.refreshEditorDecorations(editor);
    }
    void vscode.window.showInformationMessage(
      `ProveIt review complete (${artifact.policy.verdict}): ` +
        `${artifact.policy.counts_by_level.PROVEN ?? 0} PROVEN, ` +
        `${artifact.policy.counts_by_level.CONFIRMED ?? 0} CONFIRMED.`
    );
  }

  dispose(): void {
    this.diagnostics.dispose();
    this.provenDecor.dispose();
    this.confirmedDecor.dispose();
  }
}
