import * as assert from "node:assert/strict";
import * as path from "node:path";
import * as vscode from "vscode";

export async function run(): Promise<void> {
  const ext = vscode.extensions.getExtension("roohi147.proveit-ai-vscode");
  assert.ok(ext, "ProveIt VS Code extension should be discovered");
  const api = (await ext.activate()) as {
    reviewController: {
      publishArtifact: (root: string, art: unknown) => void;
    };
  };

  const cmds = await vscode.commands.getCommands(true);
  for (const expected of [
    "proveit.ask",
    "proveit.reviewChanges",
    "proveit.setApiKey",
    "proveit.reindex",
    "proveit.clearDiagnostics",
  ]) {
    assert.ok(cmds.includes(expected), `Command missing: ${expected}`);
  }

  // Verify publishing findings populates VS Code Problems panel Diagnostics cleanly.
  const wsRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? path.resolve(".");
  api.reviewController.publishArtifact(wsRoot, {
    schema_version: "1.0",
    base_sha: "abc",
    head_sha: "def",
    pr_summary: "test",
    findings: [],
    total_tokens: 0,
    total_cost_usd: 0,
    total_latency_ms: 1,
    policy: {
      verdict: "ACTION_REQUIRED",
      inline_findings: [
        {
          fingerprint: "fp_ext_test",
          title: "Sample finding",
          category: "bug",
          severity: "high",
          file: "app.py",
          start_line: 1,
          end_line: 2,
          summary: "Proven bug",
          evidence_level: "PROVEN",
        },
      ],
      summary_only_findings: [],
      collapsed_unverified: [],
      dropped_unverified_count: 0,
      counts_by_level: { PROVEN: 1, CONFIRMED: 0, UNVERIFIED: 0 },
    },
  });

  const targetUri = vscode.Uri.file(path.join(wsRoot, "app.py"));
  const diags = vscode.languages.getDiagnostics(targetUri);
  assert.equal(diags.length, 1);
  assert.match(diags[0]?.message ?? "", /\[PROVEN\] Sample finding/);
}
