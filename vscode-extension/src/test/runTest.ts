import * as path from "node:path";
import { runTests } from "@vscode/test-electron";

async function main(): Promise<void> {
  const extensionDevelopmentPath = path.resolve(__dirname, "../../..");
  const extensionTestsPath = path.resolve(__dirname, "./suite/extension.test");
  await runTests({ extensionDevelopmentPath, extensionTestsPath });
}

void main().catch((err: unknown) => {
  console.error("Failed to run @vscode/test-electron tests:", err);
  process.exit(1);
});
