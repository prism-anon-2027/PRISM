"""PRISM-Subspace: Physics-Reflected Lie-Algebraic Subspace Synthesis via Frontier LLM APIs.

Implements Module 1 of PRISM:
1. Environment-driven OpenAI-compatible frontier LLM client (with automatic failover,
   secret redaction, token/latency ledgering, and gitignored content-addressed cache).
2. Compilation of BSIM4 operating-point telemetry ``Phi_OP(x_a)`` and cross-corner
   conflict matrix ``Delta_PVT(x_a)`` into a symmetry-invariant repair shift
   ``delta_0 = Pi_O tilde{delta}_0`` and rank-revealing SVD orthonormal basis
   ``U_e = orth(Pi_O V_e) in R^{d x r_eff}`` over the abelian multiplicative Lie
   algebra ``g ~= R^d``.
3. Candidate parameterization ``x(u, u_perp) = clip(c_e + U_e diag(s_e) u +
   gamma_perp Pi_O (I - U_e U_e^T) u_perp)`` satisfying Proposition 1(1)--(3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError

import numpy as np
from scipy.linalg import orth

from libs.prism.benchmarks import PrismTask
from libs.prism.pdk_compiler import prism_cache_dir
from libs.prism.spice_batch import ConditionLedger


def _load_local_api_env() -> dict[str, str]:
    """Load untracked API env from environment, repo .env, or ~/.prism_api_env without exposing secrets."""
    env = dict(os.environ)
    repo_dotenv = Path(__file__).resolve().parents[2] / ".env"
    for env_file in (repo_dotenv, Path.home() / ".prism_api_env"):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k:
                        env.setdefault(k, v)
    return env


def redact_secrets(text: str) -> str:
    """Strip any API keys or private relay domains from error/status strings."""
    if not text:
        return ""
    out = re.sub(r"sk-[A-Za-z0-9_\-]{10,}", "sk-REDACTED", text)
    out = re.sub(r"https?://[^\s\"'>]+", "https://REDACTED_ENDPOINT", out)
    return out


@dataclass
class LLMCallResult:
    """Sanitized frontier LLM response record."""

    model: str
    ok: bool
    text: str
    parsed: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cached: bool = False
    error: str | None = None


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse the outermost JSON object from an LLM completion."""
    if not raw_text:
        return {}
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            # Repair trailing commas if present
            repaired = re.sub(r",\s*([\}\]])", r"\1", snippet)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                return {}
    return {}


class FrontierLLMClient:
    """OpenAI-compatible API client strictly scoped for experiment-time LLM calls."""

    def __init__(
        self,
        model: str = "claude-sonnet-5",
        temperature: float = 0.2,
        max_tokens: int = 1400,
        use_cache: bool = True,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_cache = use_cache
        self.timeout_s = timeout_s
        env = _load_local_api_env()
        bases = [
            env.get("PRISM_API_BASE", "").strip(),
            env.get("PRISM_API_BASE_FALLBACK", "").strip(),
            env.get("OPENAI_BASE_URL", "").strip(),
        ]
        keys = [
            env.get("PRISM_API_KEY", "").strip(),
            env.get("PRISM_API_KEY_ALT", "").strip(),
            env.get("OPENAI_API_KEY", "").strip(),
        ]
        self._bases = [b.rstrip("/") for b in bases if b]
        self._keys = [k for k in keys if k]
        self._cache_dir = prism_cache_dir() / "llm_responses"
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def configured(self) -> bool:
        return bool(self._bases and self._keys)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        ledger: ConditionLedger | None = None,
        cache_salt: str = "",
    ) -> LLMCallResult:
        if self.model in ("zero_llm", "0-llm", "none"):
            return LLMCallResult(model=self.model, ok=False, text="", error="zero_llm_mode")

        key_material = json.dumps(
            {
                "model": self.model,
                "temp": self.temperature,
                "sys": system_prompt,
                "usr": user_prompt,
                "salt": cache_salt,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]
        safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.model)
        cache_file = self._cache_dir / f"{safe_model}_{digest}.json"

        if self.use_cache and cache_file.is_file():
            try:
                saved = json.loads(cache_file.read_text(encoding="utf-8"))
                res = LLMCallResult(
                    model=self.model,
                    ok=bool(saved.get("ok", True)),
                    text=str(saved.get("text", "")),
                    parsed=dict(saved.get("parsed") or {}),
                    prompt_tokens=int(saved.get("prompt_tokens", 0)),
                    completion_tokens=int(saved.get("completion_tokens", 0)),
                    seconds=float(saved.get("seconds", 0.0)),
                    cached=True,
                )
                if ledger is not None and res.ok:
                    ledger.llm_calls += 1
                    ledger.llm_seconds += res.seconds
                    ledger.llm_prompt_tokens += res.prompt_tokens
                    ledger.llm_completion_tokens += res.completion_tokens
                return res
            except Exception:
                pass

        if not self.configured:
            return LLMCallResult(
                model=self.model,
                ok=False,
                text="",
                error="missing_api_credentials",
            )

        payload_bytes = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")

        t0 = time.perf_counter()
        last_err = "unknown_error"
        for attempt in range(4):
            base = self._bases[attempt % len(self._bases)]
            api_key = self._keys[(attempt // len(self._bases)) % len(self._keys)]
            endpoint = f"{base}/chat/completions"
            req = urlrequest.Request(
                endpoint,
                data=payload_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "PRISM-Research-Harness/1.0",
                },
                method="POST",
            )
            try:
                with urlrequest.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
                    raw = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                choices = raw.get("choices") or []
                txt = str(choices[0].get("message", {}).get("content", "")) if choices else ""
                usage = raw.get("usage") or {}
                ptok = int(usage.get("prompt_tokens", max(1, len(system_prompt + user_prompt) // 4)))
                ctok = int(usage.get("completion_tokens", max(1, len(txt) // 4)))
                parsed = _extract_json_object(txt)
                res = LLMCallResult(
                    model=self.model,
                    ok=bool(txt),
                    text=txt,
                    parsed=parsed,
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    seconds=round(dt, 4),
                    cached=False,
                )
                if res.ok and self.use_cache:
                    tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(
                        json.dumps(
                            {
                                "model": self.model,
                                "ok": True,
                                "text": txt,
                                "parsed": parsed,
                                "prompt_tokens": ptok,
                                "completion_tokens": ctok,
                                "seconds": round(dt, 4),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    tmp.replace(cache_file)
                if ledger is not None:
                    ledger.llm_calls += 1
                    ledger.llm_seconds += dt
                    ledger.llm_prompt_tokens += ptok
                    ledger.llm_completion_tokens += ctok
                return res
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}")
                time.sleep(0.6 * (attempt + 1))

        dt = time.perf_counter() - t0
        return LLMCallResult(
            model=self.model,
            ok=False,
            text="",
            seconds=round(dt, 4),
            error=last_err,
        )


# ---------------------------------------------------------------------------
# PRISM-Subspace State & Lie-Algebraic Orthonormal Subspace Representation
# ---------------------------------------------------------------------------
@dataclass
class LieSubspaceState:
    """Active symmetry-invariant Lie-algebraic subspace around anchor ``c_e``."""

    epoch: int
    anchor_x: np.ndarray        # x_a^{(e)} in [0, 1]^d
    repair_shift: np.ndarray    # delta_0^{(e)} = Pi_O tilde{delta}_0
    center_x: np.ndarray        # c_e = clip(Pi_O x_a + delta_0, 0, 1)
    basis_u: np.ndarray         # U_e in R^{d x r_eff}, U_e^T U_e = I, Pi_O U_e = U_e
    step_scales: np.ndarray     # s_e Euclidean column scales
    gamma_perp: float           # orthogonal complement escape weight in [0, 1)
    pi_orbit: np.ndarray        # Pi_O in R^{d x d}
    diagnosis: str = ""
    llm_used: bool = False
    alt_center_x: np.ndarray | None = None

    @property
    def r_eff(self) -> int:
        return int(self.basis_u.shape[1])

    def map_to_x(self, u: np.ndarray, u_perp: np.ndarray | None = None) -> np.ndarray:
        """Evaluate Proposition 1 candidate map ``x(u, u_perp) in [0, 1]^d``."""
        u_arr = np.clip(np.asarray(u, dtype=float), -1.0, 1.0)
        in_sub = self.basis_u @ (self.step_scales * u_arr)
        if u_perp is None or self.gamma_perp <= 0.0:
            orth_part = np.zeros_like(self.center_x)
        else:
            up = np.clip(np.asarray(u_perp, dtype=float), -1.0, 1.0)
            proj_orth = up - self.basis_u @ (self.basis_u.T @ up)
            orth_part = self.gamma_perp * (self.pi_orbit @ proj_orth)
        return np.clip(self.center_x + in_sub + orth_part, 0.0, 1.0)

    def project_coords(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decompose ``x - c_e`` into subspace coordinates ``z_sub`` and orthogonal residual ``z_perp``."""
        dx = self.pi_orbit @ (np.asarray(x, dtype=float) - self.center_x)
        z_sub = self.basis_u.T @ dx
        z_perp = dx - self.basis_u @ z_sub
        return z_sub, z_perp


SUBSPACE_SYSTEM_PROMPT = """You are an expert analog/mixed-signal IC physicist compiling a physics-reflected operating-point repair shift and low-rank Lie-algebraic sizing subspace over normalized parameters x in [0, 1]^d.
Given:
1. Circuit topology & full parameter table (x_i = 0 maps to physical min, x_i = 1 maps to physical max; log vs lin scaling is tagged per variable).
2. Live BSIM4 .op transistor saturation telemetry (cutoff/triode/subthreshold/saturation regions, Vds - Vdsat headroom, gm/Id, gm/gds) if provided.
3. Cross-corner PVT specification margins at nominal vs. worst corners (margin >= 0 means spec met; margin < 0 means violated) and top historical elite designs.

Return ONLY a single valid JSON object with this exact schema:
{
  "diagnosis": "Concise 1-2 sentence physical root cause of operating-point & cross-corner conflicts",
  "repair_shift": {"<var_name>": <delta_float in [-0.45, 0.45]>, ...},
  "coupled_basis": [
    {"name": "<physical_mechanism>", "weights": {"<var_name>": <float in [-1.0, 1.0]>, ...}},
    ...
  ],
  "step_scales": [<float in [0.18, 0.45]>, ...]
}
Rules:
- In repair_shift, adjust ONLY the 3 to 8 bottleneck parameters relative to current x (preserving working elite coordinates on other variables) to resolve operating-point saturation, DC gain, UGF/PM pole-splitting, or power/headroom violations across PVT corners.
- Provide r coupled_basis vectors (4 <= r <= 6), each coupling 3 to 8 physically interacting variables (e.g., Miller/damping C & nulling R vs output gm; bias current vs mirror W/M; cascode L vs gain/headroom).
- Keep matched differential/mirror/cascode orbit weights identical.
- Output compact raw JSON only, no prose outside JSON."""


def _parse_vector_from_dict(
    mapping: dict[str, Any],
    var_names: list[str],
    clip_lim: float,
) -> np.ndarray:
    d = len(var_names)
    vec = np.zeros(d, dtype=float)
    name_to_idx = {n: i for i, n in enumerate(var_names)}
    lower_to_idx = {n.lower(): i for i, n in enumerate(var_names)}
    for k, raw_v in (mapping or {}).items():
        try:
            val = float(raw_v)
        except (TypeError, ValueError):
            continue
        ks = str(k).strip()
        idx = name_to_idx.get(ks)
        if idx is None:
            idx = lower_to_idx.get(ks.lower())
        if idx is None and ks.isdigit() and int(ks) < d:
            idx = int(ks)
        if idx is not None and np.isfinite(val):
            vec[idx] = float(np.clip(val, -clip_lim, clip_lim))
    return vec


def _fallback_conflict_basis(
    pi_orbit: np.ndarray,
    history_x: list[np.ndarray],
    history_scores: list[float],
    r_target: int,
    rng: np.random.Generator,
    existing_u: np.ndarray | None = None,
) -> np.ndarray:
    """Construct symmetry-preserving orthonormal columns via empirical sensitivity/PCA + random completion."""
    d = pi_orbit.shape[0]
    cols: list[np.ndarray] = []
    if existing_u is not None and existing_u.size > 0:
        cols.extend([existing_u[:, j] for j in range(existing_u.shape[1])])

    if len(history_x) >= 4:
        X = np.stack(history_x, axis=0) @ pi_orbit
        y = np.asarray(history_scores, dtype=float)
        # Rank-weighted top elites vs median center
        order = np.argsort(y)  # lower fitness is better
        k_top = max(2, len(order) // 3)
        mu_top = np.mean(X[order[:k_top]], axis=0)
        mu_all = np.mean(X, axis=0)
        grad_dir = pi_orbit @ (mu_top - mu_all)
        if np.linalg.norm(grad_dir) > 1e-8:
            cols.append(grad_dir / np.linalg.norm(grad_dir))
        Xc = X[order[: max(4, len(order) // 2)]] - mu_top
        if Xc.shape[0] >= 2:
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            for row in vt[:r_target]:
                v = pi_orbit @ row
                if np.linalg.norm(v) > 1e-8:
                    cols.append(v / np.linalg.norm(v))

    # Pad with random symmetry-projected vectors until rank reaches min(r_target, rank(Pi_O))
    orbit_rank = int(round(np.trace(pi_orbit)))
    goal_r = min(r_target, orbit_rank)
    for _ in range(goal_r * 3 + 4):
        if cols:
            M = np.column_stack(cols)
            U = orth(pi_orbit @ M, rcond=1e-8)
            if U.shape[1] >= goal_r:
                return U[:, :goal_r]
        rv = pi_orbit @ rng.standard_normal(d)
        if np.linalg.norm(rv) > 1e-8:
            cols.append(rv / np.linalg.norm(rv))

    M = np.column_stack(cols) if cols else pi_orbit
    U = orth(pi_orbit @ M, rcond=1e-8)
    return U[:, : max(1, min(goal_r, U.shape[1]))]


def synthesize_prism_subspace(
    task: PrismTask,
    epoch: int,
    anchor_x: np.ndarray,
    anchor_op_telemetry: dict[str, Any] | None,
    corner_margins: dict[str, dict[str, float]],
    history_x: list[np.ndarray],
    history_fitness: list[float],
    prior_summaries: list[str],
    llm_client: FrontierLLMClient | None,
    ledger: ConditionLedger | None,
    rng: np.random.Generator,
    r_target: int = 5,
    gamma_perp: float = 0.16,
    use_symmetry: bool = True,
    use_op_telemetry: bool = True,
    seed_tag: str = "",
) -> LieSubspaceState:
    """Synthesize epoch ``e`` Lie-algebraic subspace ``(c_e, U_e, s_e, gamma_perp)``."""
    d = task.dim
    pi_orbit = task.symmetry_projector() if use_symmetry else np.eye(d, dtype=float)
    sym_anchor = np.clip(pi_orbit @ np.asarray(anchor_x, dtype=float), 0.0, 1.0)
    decoded = task.decode(sym_anchor)
    var_names = [v.name for v in task.variables]

    # Map orbit indices for prompt clarity
    orbit_of: dict[int, int] = {}
    if use_symmetry:
        for oid, orb in enumerate(task.symmetry_orbits):
            for idx in orb:
                orbit_of[idx] = oid

    delta_0 = np.zeros(d, dtype=float)
    alt_center: np.ndarray | None = None
    raw_cols: list[np.ndarray] = []
    scales_list: list[float] = []
    diagnosis = "empirical_pca_fallback"
    llm_ok = False

    if llm_client is not None and llm_client.model not in ("zero_llm", "0-llm", "none"):
        var_rows = []
        for idx, v in enumerate(task.variables):
            orb_tag = f"orbit_{orbit_of[idx]}" if idx in orbit_of else "free"
            enc_tag = "int" if v.integer else ("log" if v.log else "lin")
            var_rows.append(
                f"{idx}:{v.name}({v.kind},{enc_tag}, x={sym_anchor[idx]:.3f}, phys={decoded[v.name]:.4g} in [{v.lo:.3g},{v.hi:.3g}], {orb_tag})"
            )
        elites_summary = []
        if len(history_fitness) >= 2:
            ord_idx = np.argsort(np.asarray(history_fitness, dtype=float))[:3]
            for ei in ord_idx:
                ex = np.clip(pi_orbit @ history_x[int(ei)], 0.0, 1.0)
                elites_summary.append(
                    {
                        "fitness": round(float(history_fitness[int(ei)]), 3),
                        "x": [round(float(val), 3) for val in ex],
                    }
                )
        payload: dict[str, Any] = {
            "task": task.name,
            "family": task.family,
            "pdk": task.pdk,
            "vdd_nom_v": task.vdd_nom,
            "topology": task.topology_summary,
            "epoch": epoch,
            "r_target": r_target,
            "specs": [f"{s.metric} {s.direction} {s.threshold:g}" for s in task.specs],
            "parameters": var_rows,
            "pvt_corner_margins": corner_margins,
            "top_elites": elites_summary,
            "prior_epochs": prior_summaries[-3:],
        }
        if use_op_telemetry and anchor_op_telemetry is not None:
            payload["bsim4_op_telemetry"] = anchor_op_telemetry

        user_prompt = json.dumps(payload, indent=1)
        call_res = llm_client.chat_json(
            SUBSPACE_SYSTEM_PROMPT,
            user_prompt,
            ledger=ledger,
            cache_salt=f"{task.name}_ep{epoch}_{seed_tag}_op{int(use_op_telemetry)}_sym{int(use_symmetry)}",
        )
        if call_res.ok and call_res.parsed:
            p = call_res.parsed
            diagnosis = str(p.get("diagnosis", "llm_subspace"))[:240]
            raw_shift = _parse_vector_from_dict(p.get("repair_shift") or {}, var_names, clip_lim=0.45)
            delta_0 = pi_orbit @ raw_shift

            basis_items = p.get("coupled_basis") or []
            raw_scales = p.get("step_scales") or []
            for bi, item in enumerate(basis_items[: r_target + 2]):
                w_dict = item.get("weights") if isinstance(item, dict) else None
                if isinstance(w_dict, dict):
                    v_col = pi_orbit @ _parse_vector_from_dict(w_dict, var_names, clip_lim=1.0)
                    if np.linalg.norm(v_col) > 1e-8:
                        raw_cols.append(v_col / np.linalg.norm(v_col))
                        sc = float(raw_scales[bi]) if bi < len(raw_scales) and isinstance(raw_scales[bi], (int, float)) else 0.32
                        scales_list.append(float(np.clip(sc, 0.16, 0.45)))
            llm_ok = len(raw_cols) > 0 or np.linalg.norm(delta_0) > 1e-6

    center_x = np.clip(sym_anchor + delta_0, 0.0, 1.0)
    u_init = orth(pi_orbit @ np.column_stack(raw_cols), rcond=1e-8) if raw_cols else None
    basis_u = _fallback_conflict_basis(
        pi_orbit=pi_orbit,
        history_x=history_x,
        history_scores=history_fitness,
        r_target=r_target,
        rng=rng,
        existing_u=u_init,
    )
    # Re-project once more and re-orthonormalize so ||Pi_O U_e - U_e|| < 1e-14 and ||U_e^T U_e - I|| < 1e-14
    basis_u = orth(pi_orbit @ basis_u, rcond=1e-8)
    r_eff = basis_u.shape[1]
    if len(scales_list) < r_eff:
        scales_list.extend([0.32] * (r_eff - len(scales_list)))
    # Convert coordinate-space half-widths s_e in [0.16, 0.45] to Euclidean scales along unit-L2 columns U_{e,j}
    col_linf = np.maximum(np.max(np.abs(basis_u), axis=0), 0.22)
    step_scales = np.asarray(scales_list[:r_eff], dtype=float) / col_linf

    return LieSubspaceState(
        epoch=epoch,
        anchor_x=sym_anchor,
        repair_shift=delta_0,
        center_x=center_x,
        basis_u=basis_u,
        step_scales=step_scales,
        gamma_perp=float(gamma_perp),
        pi_orbit=pi_orbit,
        diagnosis=diagnosis,
        llm_used=llm_ok,
        alt_center_x=alt_center,
    )
