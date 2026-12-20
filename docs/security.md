# Sandbox Security & Residual Risks

ProveIt executes repository code, generated tests, and Ask verification snippets **exclusively inside ephemeral Docker containers**. Untrusted repository code (`setup.py`, `conftest.py`, tests, or application modules) is never imported or executed on the host.

## 1. Two-Step Execution Architecture

1. **Step 1 — Dependency Image Build (`EnvBuilder`):**
   - Only declared dependencies (e.g., `requirements*.txt`) are parsed and validated against shell metacharacters.
   - A minimal non-root image (`USER 10001:10001`) is built once and cached under `proveit-sandbox:<hash16>`.
   - Network access is permitted **only** during this dependency-install build layer.
2. **Step 2 — Offline Run (`DockerSandboxRunner`):**
   - Every test or Python snippet executes in a fresh container with:
     - `--network none` (`network_disabled=True`)
     - Non-root user (`65534:65534` by default)
     - Read-only root filesystem (`read_only=True`) and read-only repository mount (`/repo:ro`)
     - Writable `tmpfs` only on `/tmp` (`rw,noexec,nosuid,nodev,size=256m`)
     - All Linux capabilities dropped (`cap_drop=["ALL"]`) and `security_opt=["no-new-privileges:true"]`
     - Process limit (`pids_limit=256`), CPU limit (`1.0` CPU default), RAM + swap cap (`mem_limit == memswap_limit == "1g"`)
     - Wall-clock timeout with forced `container.kill()` and `container.remove(force=True)`
     - No Docker socket mount and no host environment variables forwarded
     - Automatic gVisor (`runsc`) detection when available in `docker info`, falling back to hardened `runc`

## 2. Residual Risks & Mitigations

- **Kernel attack surface under `runc`:** On Docker Desktop (Windows/WSL2) or standard Linux setups without gVisor (`runsc`), containers share the host/VM kernel. Installing gVisor (`runsc`) in production Linux runners reduces kernel exploit risk.
- **Malicious package build hooks in Step 1:** Installing untrusted PyPI packages (`pip install`) executes package build/install hooks during Step 1 when network is enabled. Mitigations: validate declared requirement specs, install only declared dependencies (never arbitrary `setup.py` from arbitrary PR diffs without user config), and run builds as non-privileged builders in disposable CI/worker VMs.
- **Resource exhaustion during parallel runs:** High worker concurrency can multiply container memory (`N * 1 GiB`). App mode enforces worker concurrency limits (Phase 17).
- **JUnit XML parsing:** Untrusted XML emitted by sandboxed tests is screened for `<!DOCTYPE` / `<!ENTITY` directives before parsing via `xml.etree.ElementTree`.
