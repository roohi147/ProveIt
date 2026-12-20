import { ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import * as vscode from "vscode";
import { ProveItClient } from "./client";
import { parseHandshakeLine } from "./handshake";
import { LocalServerHandshake } from "./types";

export { parseHandshakeLine };

const INSTALL_HELP_URL = "https://github.com/roohi147/ProveIt#quickstart";

/**
 * Manages auto-starting `proveit serve` on `127.0.0.1` for the open workspace.
 */
export class LocalServerManager implements vscode.Disposable {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private handshake: LocalServerHandshake | null = null;
  private starting: Promise<ProveItClient> | null = null;

  async getClient(workspaceRoot: string): Promise<ProveItClient> {
    if (this.handshake && this.proc && !this.proc.killed) {
      return new ProveItClient(this.handshake);
    }
    if (this.starting) {
      return this.starting;
    }
    this.starting = this.startProcess(workspaceRoot).finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  private async startProcess(workspaceRoot: string): Promise<ProveItClient> {
    const cfg = vscode.workspace.getConfiguration("proveit");
    const exe = cfg.get<string>("executablePath", "proveit").trim() || "proveit";

    return new Promise<ProveItClient>((resolve, reject) => {
      const child = spawn(
        exe,
        ["serve", "--repo", workspaceRoot, "--host", "127.0.0.1", "--port", "0"],
        { cwd: workspaceRoot, stdio: ["pipe", "pipe", "pipe"] }
      );
      this.proc = child;

      let settled = false;
      let stdoutBuf = "";
      let stderrBuf = "";

      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          this.dispose();
          reject(new Error(`Timed out waiting for 'proveit serve': ${stderrBuf}`));
        }
      }, 20_000);

      child.stdout.on("data", (chunk: Buffer) => {
        stdoutBuf += chunk.toString("utf-8");
        const lines = stdoutBuf.split(/\r?\n/);
        stdoutBuf = lines.pop() ?? "";
        for (const line of lines) {
          const hs = parseHandshakeLine(line);
          if (hs && !settled) {
            settled = true;
            clearTimeout(timer);
            this.handshake = hs;
            resolve(new ProveItClient(hs));
            return;
          }
        }
      });

      child.stderr.on("data", (chunk: Buffer) => {
        stderrBuf += chunk.toString("utf-8");
      });

      child.on("error", (err: NodeJS.ErrnoException) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          if (err.code === "ENOENT") {
            void vscode.window
              .showErrorMessage(
                "ProveIt CLI ('proveit') was not found on PATH. Install with `pip install proveit-ai` or `uv tool install proveit-ai`.",
                "Setup Guide"
              )
              .then((choice) => {
                if (choice === "Setup Guide") {
                  void vscode.env.openExternal(vscode.Uri.parse(INSTALL_HELP_URL));
                }
              });
          }
          reject(err);
        }
      });

      child.on("exit", (code) => {
        this.proc = null;
        this.handshake = null;
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          reject(new Error(`proveit serve exited with code ${code}: ${stderrBuf}`));
        }
      });
    });
  }

  dispose(): void {
    if (this.proc && !this.proc.killed) {
      this.proc.kill();
    }
    this.proc = null;
    this.handshake = null;
  }
}
