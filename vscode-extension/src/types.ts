export type EvidenceLevel = "PROVEN" | "CONFIRMED" | "UNVERIFIED";

export interface Citation {
  file: string;
  start_line: number;
  end_line: number;
  commit_sha: string;
  symbol?: string | null;
  quoted_code?: string;
  verified_deterministic: boolean;
  entailment_supported?: boolean | null;
}

export interface AnswerClaim {
  text: string;
  citations: Citation[];
  evidence_level: EvidenceLevel;
  verified: boolean;
}

export interface ExecutedCheck {
  snippet: string;
  exit_code: number;
  stdout: string;
  stderr: string;
  verified_by_execution: boolean;
  impossible_reason?: string;
}

export interface AskResult {
  run_id: string;
  question: string;
  repo: string;
  commit_sha: string;
  answer_markdown: string;
  claims: AnswerClaim[];
  removed_claims: AnswerClaim[];
  executed_checks: ExecutedCheck[];
  abstained: boolean;
  searched_for: string[];
  confidence: number;
  claims_verified_count: number;
  claims_total_count: number;
  partial: boolean;
  total_tokens: number;
  cost_usd: number;
  latency_ms: number;
  cache_hit?: boolean;
}

export interface ReviewFinding {
  fingerprint: string;
  title: string;
  category: string;
  severity: "critical" | "high" | "medium" | "low";
  file: string;
  start_line: number;
  end_line: number;
  summary: string;
  suggested_fix?: string;
  evidence_level: EvidenceLevel;
  confirmation_reasons?: string[];
  static_rule_id?: string | null;
}

export interface PolicyDecision {
  verdict: "ACTION_REQUIRED" | "COMMENTS" | "CLEAN";
  inline_findings: ReviewFinding[];
  summary_only_findings: ReviewFinding[];
  collapsed_unverified: ReviewFinding[];
  dropped_unverified_count: number;
  counts_by_level: Record<string, number>;
}

export interface ReviewArtifact {
  schema_version: string;
  base_sha: string;
  head_sha: string;
  pr_summary: string;
  findings: ReviewFinding[];
  policy: PolicyDecision;
  total_tokens: number;
  total_cost_usd: number;
  total_latency_ms: number;
}

export interface LocalStatusResponse {
  version: string;
  repo_root: string;
  commit_sha: string;
  indexing_state: string;
  indexed_chunks: number;
}

export interface LocalServerHandshake {
  host: string;
  port: number;
  token: string;
}

export interface AskRequestOptions {
  question: string;
  rev?: string;
  provider?: string;
  fast_model?: string;
  strong_model?: string;
  api_key?: string;
  local_only?: boolean;
  hash_embed?: boolean;
}

export interface ReviewRequestOptions {
  base_ref?: string;
  include_uncommitted?: boolean;
  provider?: string;
  fast_model?: string;
  strong_model?: string;
  api_key?: string;
  local_only?: boolean;
  hash_embed?: boolean;
}
