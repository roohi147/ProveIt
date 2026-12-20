import * as vscode from "vscode";
import { AskViewProvider } from "./askViewProvider";
import { ReviewDiagnosticsController } from "./reviewProvider";
import { LocalServerManager } from "./serverManager";

const SECRET_PREFIX = "proveit.apiKey.";

export function secretStorageKey(provider: string): string {
  return `${SECRET_PREFIX}${provider.trim().toLowerCase()}`;
}

export function activate(context: vscode.ExtensionContext): {
  serverManager: LocalServerManager;
  reviewController: ReviewDiagnosticsController;
} {
  const serverManager = new LocalServerManager();

  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 50);
  statusBar.command = "proveit.reindex";
  const updateStatusBar = (state: string, chunks?: number): void => {
    const suffix = typeof chunks === "number" ? ` (${chunks} chunks)` : "";
    statusBar.text = `$(shield) ProveIt: ${state}${suffix}`;
    statusBar.tooltip = "Click to reindex workspace for ProveIt Ask & Review";
    statusBar.show();
  };
  updateStatusBar("idle");

  const getWorkspaceRoot = (): string | undefined =>
    vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;

  const getApiKey = async (provider: string): Promise<string | undefined> => {
    if (provider.trim().toLowerCase() === "ollama") {
      return undefined;
    }
    return context.secrets.get(secretStorageKey(provider));
  };

  const askProvider = new AskViewProvider(
    serverManager,
    getWorkspaceRoot,
    getApiKey,
    updateStatusBar
  );
  const reviewController = new ReviewDiagnosticsController(
    serverManager,
    getWorkspaceRoot,
    getApiKey
  );

  context.subscriptions.push(
    serverManager,
    statusBar,
    reviewController,
    vscode.window.registerWebviewViewProvider(AskViewProvider.viewType, askProvider),
    vscode.window.onDidChangeActiveTextEditor((ed) => reviewController.refreshEditorDecorations(ed)),
    vscode.commands.registerCommand("proveit.ask", async () => {
      const q = await vscode.window.showInputBox({
        prompt: "Ask ProveIt about this codebase",
        placeHolder: "Where is auth handled?",
      });
      if (q) {
        await askProvider.askQuestion(q);
      }
    }),
    vscode.commands.registerCommand("proveit.reviewChanges", async () => {
      await reviewController.reviewMyChanges();
    }),
    vscode.commands.registerCommand("proveit.clearDiagnostics", () => {
      reviewController.clear();
    }),
    vscode.commands.registerCommand("proveit.reindex", async () => {
      const ws = getWorkspaceRoot();
      if (!ws) {
        void vscode.window.showErrorMessage("Open a workspace folder before indexing.");
        return;
      }
      updateStatusBar("indexing...");
      try {
        const cfg = vscode.workspace.getConfiguration("proveit");
        const client = await serverManager.getClient(ws);
        const res = await client.reindex("HEAD", cfg.get<boolean>("hashEmbed", false));
        updateStatusBar(res.indexing_state, res.indexed_chunks);
      } catch (err) {
        updateStatusBar("error");
        void vscode.window.showErrorMessage(
          `ProveIt reindex failed: ${err instanceof Error ? err.message : String(err)}`
        );
      }
    }),
    vscode.commands.registerCommand("proveit.setApiKey", async () => {
      const cfg = vscode.workspace.getConfiguration("proveit");
      const currentProvider = cfg.get<string>("provider", "gemini");
      const provider = await vscode.window.showQuickPick(
        ["gemini", "openai", "anthropic"],
        { placeHolder: `Select provider to store API key in VS Code SecretStorage (current: ${currentProvider})` }
      );
      if (!provider) {
        return;
      }
      const key = await vscode.window.showInputBox({
        prompt: `Enter API key for '${provider}' (stored securely in VS Code SecretStorage, never settings.json)`,
        password: true,
        ignoreFocusOut: true,
      });
      if (key !== undefined) {
        if (key.trim() === "") {
          await context.secrets.delete(secretStorageKey(provider));
          void vscode.window.showInformationMessage(`Cleared ProveIt API key for '${provider}'.`);
        } else {
          await context.secrets.store(secretStorageKey(provider), key.trim());
          void vscode.window.showInformationMessage(
            `Stored ProveIt API key for '${provider}' in VS Code SecretStorage.`
          );
        }
      }
    })
  );

  return { serverManager, reviewController };
}

export function deactivate(): void {
  // Subscriptions dispose child `proveit serve` process cleanly.
}
