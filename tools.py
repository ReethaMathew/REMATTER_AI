"""Specialized tools and safety checker for ReMatter AI.

Implements six standalone tools separate from any UI layer:
1. repair_tool()     - Repair methods, required tools/materials, safe steps.
2. reuse_tool()      - Practical alternative uses and instructions.
3. recycling_tool()  - Recyclability, preparation, and segregation rules.
4. upcycling_tool()  - Creative transformation ideas, materials, and steps.
5. disposal_tool()   - Responsible disposal and generic authorized facility types.
6. safety_checker()  - Hazard detection, precautions, and unsafe action blocking.

Each tool accepts `(user_input, rag_context)` and returns a structured dict
that `agent.py` can inspect, present, or combine with an LLM explanation.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv

try:
    import groq as groq_sdk
    from groq import Groq
except ImportError:  # Allows offline / pre-install usage and unit testing
    groq_sdk = None  # type: ignore[assignment]
    Groq = None  # type: ignore[assignment]

load_dotenv()
logger = logging.getLogger(__name__)


AVAILABLE_TOOLS: List[str] = [
    "Repair",
    "Reuse",
    "Recycle",
    "Upcycle",
    "Disposal",
    "Safety Check",
]

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Vetted Groq models known to support function / tool calling
TOOL_CALLING_MODELS: Dict[str, str] = {
    "llama-3.3-70b-versatile": "Llama 3.3 70B Versatile (Recommended)",
    "llama-3.1-8b-instant": "Llama 3.1 8B Instant (Fast)",
    "meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout 17B",
    "meta-llama/llama-4-maverick-17b-128e-instruct": "Llama 4 Maverick 17B",
    "qwen/qwen3-32b": "Qwen 3 32B",
    "openai/gpt-oss-120b": "GPT-OSS 120B",
    "openai/gpt-oss-20b": "GPT-OSS 20B",
}

NON_TOOL_CALLING_PREFIXES: Tuple[str, ...] = (
    "whisper",
    "distil-whisper",
    "playai-tts",
    "llama-guard",
    "meta-llama/llama-guard",
)


class GroqIntegrationError(Exception):
    """Sanitized exception for Groq API key, model, and connectivity errors."""

    def __init__(self, error_type: str, message: str) -> None:
        self.error_type = error_type
        super().__init__(message)


def redact_api_key(text: str, api_key: Optional[str] = None) -> str:
    """Remove any API keys or `gsk_...` tokens before displaying or logging."""
    cleaned = str(text or "")
    for candidate in (api_key, os.getenv("GROQ_API_KEY")):
        if candidate and len(candidate.strip()) >= 6:
            cleaned = cleaned.replace(candidate.strip(), "[REDACTED_API_KEY]")
    cleaned = re.sub(r"gsk_[A-Za-z0-9_-]{8,}", "[REDACTED_API_KEY]", cleaned)
    return cleaned


def get_groq_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Load GROQ_API_KEY from `.env` or an explicit runtime override safely."""
    load_dotenv()
    raw = explicit_key if (explicit_key and explicit_key.strip()) else os.getenv("GROQ_API_KEY", "")
    resolved = raw.strip()
    if not resolved or resolved == "your_groq_api_key_here":
        return None
    return resolved


def check_model_tool_calling_support(
    model_name: str,
    client: Any = None,
    verify_live: bool = False,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Check whether the selected Groq model is available and supports tool calling."""
    model_id = (model_name or "").strip()
    if not model_id:
        return {
            "model": model_id,
            "supported": False,
            "available": False,
            "error_type": "unavailable_model",
            "message": "No Groq model name was provided.",
        }

    lowered = model_id.lower()
    if any(lowered.startswith(prefix) for prefix in NON_TOOL_CALLING_PREFIXES):
        return {
            "model": model_id,
            "supported": False,
            "available": True,
            "error_type": "unsupported_tool_calling",
            "message": (
                f"Model '{model_id}' does not support tool calling. "
                f"Choose a tool-capable model such as '{DEFAULT_GROQ_MODEL}'."
            ),
        }

    is_known_model = model_id in TOOL_CALLING_MODELS
    if not verify_live or client is None:
        return {
            "model": model_id,
            "supported": True if is_known_model else None,
            "available": None,
            "error_type": None,
            "message": (
                f"Model '{model_id}' is verified in the supported tool-calling registry."
                if is_known_model
                else f"Model '{model_id}' is not in the pre-verified list; live check recommended."
            ),
        }

    # Live verification against Groq API
    try:
        client.models.retrieve(model_id)
    except Exception as exc:
        err = classify_groq_exception(exc, api_key=api_key, model=model_id)
        return {
            "model": model_id,
            "supported": False,
            "available": False,
            "error_type": err.error_type,
            "message": str(err),
        }

    # If unlisted model, probe minimal tool-calling capability
    if not is_known_model:
        try:
            client.chat.completions.create(
                model=model_id,
                max_tokens=1,
                temperature=0,
                tools=get_groq_tool_schemas()[:1],
                tool_choice="auto",
                messages=[{"role": "user", "content": "ping"}],
            )
        except Exception as exc:
            err = classify_groq_exception(exc, api_key=api_key, model=model_id)
            return {
                "model": model_id,
                "supported": False,
                "available": True,
                "error_type": err.error_type,
                "message": str(err),
            }

    return {
        "model": model_id,
        "supported": True,
        "available": True,
        "error_type": None,
        "message": f"Model '{model_id}' is available on Groq and supports tool calling.",
    }


def classify_groq_exception(
    exc: Exception,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> GroqIntegrationError:
    """Convert Groq SDK exceptions into safe, user-friendly error messages."""
    raw_msg = redact_api_key(str(exc), api_key=api_key)
    lowered = raw_msg.lower()

    if groq_sdk is not None:
        if isinstance(exc, (groq_sdk.AuthenticationError, groq_sdk.PermissionDeniedError)):
            return GroqIntegrationError(
                "invalid_api_key",
                "Invalid or unauthorized Groq API key. Please check your GROQ_API_KEY in .env.",
            )
        if isinstance(exc, groq_sdk.NotFoundError):
            return GroqIntegrationError(
                "unavailable_model",
                f"Groq model '{model or 'selected'}' was not found or is unavailable.",
            )
        if isinstance(exc, groq_sdk.BadRequestError):
            if "tool" in lowered or "function" in lowered:
                return GroqIntegrationError(
                    "unsupported_tool_calling",
                    f"Model '{model or 'selected'}' does not support tool calling ({raw_msg}).",
                )
            if "model" in lowered:
                return GroqIntegrationError(
                    "unavailable_model",
                    f"Groq model '{model or 'selected'}' is unavailable or invalid ({raw_msg}).",
                )
            return GroqIntegrationError("api_error", f"Groq request rejected: {raw_msg}")
        if isinstance(exc, groq_sdk.RateLimitError):
            return GroqIntegrationError(
                "rate_limit",
                "Groq API rate limit or quota reached. Please wait a moment and try again.",
            )
        if isinstance(exc, (groq_sdk.APIConnectionError, groq_sdk.APITimeoutError)):
            return GroqIntegrationError(
                "api_connection",
                "Could not reach the Groq API (network or timeout issue). Running safe local fallback.",
            )
        if isinstance(exc, groq_sdk.APIStatusError):
            return GroqIntegrationError(
                "api_error",
                f"Groq API returned an error (status {getattr(exc, 'status_code', 'unknown')}): {raw_msg}",
            )

    if "api key" in lowered or "401" in lowered or "unauthorized" in lowered:
        return GroqIntegrationError(
            "invalid_api_key",
            "Invalid Groq API key. Please verify GROQ_API_KEY.",
        )
    return GroqIntegrationError("api_error", f"Groq API failure: {raw_msg}")


# ---------------------------------------------------------------------------
# Internal Helpers (RAG Parsing & Optional Groq Structured Generation)
# ---------------------------------------------------------------------------

def _normalize_rag_context(
    rag_context: Union[str, Dict[str, Any], None],
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """Extract plain context text, source titles, and document dicts."""
    if not rag_context:
        return "", [], []

    if isinstance(rag_context, dict):
        docs = rag_context.get("documents", []) or []
        titles = rag_context.get("titles", []) or [
            d.get("title", "") for d in docs if isinstance(d, dict) and d.get("title")
        ]
        context_text = rag_context.get("context", "") or ""
        if not context_text and docs:
            context_text = "\n\n".join(
                f"[Source: {d.get('title', 'Unknown')}]\n{d.get('content', '')}"
                for d in docs
                if isinstance(d, dict)
            )
        return context_text, titles, docs

    text = str(rag_context).strip()
    titles = re.findall(r"\[Source:\s*([^|\]]+)", text)
    titles = [t.strip() for t in titles if t.strip()]
    return text, titles, []


def _extract_field_lines(context_text: str, field_name: str) -> List[str]:
    """Pull values for a labeled field (e.g., `Hazards:`) from RAG text."""
    pattern = rf"(?im)^{re.escape(field_name)}\s*:\s*(.+)$"
    matches = re.findall(pattern, context_text)
    return [m.strip() for m in matches if m.strip() and m.strip().lower() != "none"]


def _extract_guidelines(context_text: str, max_items: int = 6) -> List[str]:
    """Extract bulleted guideline lines from retrieved RAG content."""
    bullets: List[str] = []
    for raw_line in context_text.splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            item = line[2:].strip()
            if item and item not in bullets:
                bullets.append(item)
        if len(bullets) >= max_items:
            break
    return bullets


def _call_groq_json(
    system_prompt: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Optional[Dict[str, Any]]:
    """Optionally enrich a tool's structured output via Groq JSON mode.

    Returns None when `use_llm=False` or no Groq API key is configured (offline mode),
    and raises GroqIntegrationError on invalid keys, unavailable models, or API failures.
    """
    if not use_llm:
        return None
    resolved_key = get_groq_api_key(api_key)
    if Groq is None or not resolved_key:
        return None

    chosen_model = model or DEFAULT_GROQ_MODEL
    try:
        client = Groq(api_key=resolved_key)
        response = client.chat.completions.create(
            model=chosen_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError as exc:
        logger.warning("Groq JSON parsing failed: %s", redact_api_key(str(exc), resolved_key))
        return None
    except Exception as exc:
        err = classify_groq_exception(exc, api_key=resolved_key, model=chosen_model)
        logger.warning("Groq tool enrichment failed (%s): %s", err.error_type, err)
        raise err from exc


def _build_blocked_response(
    tool_label: str,
    function_name: str,
    safety_report: Dict[str, Any],
    sources: List[str],
    extra_fields: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a uniform blocked response when safety rules override a tool."""
    hazards_str = "; ".join(safety_report["hazards"][:2]) or "Hazardous material or condition detected."
    result: Dict[str, Any] = {
        "tool": tool_label,
        "function_name": function_name,
        "status": "blocked",
        "blocked": True,
        "safety_override": True,
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": (
            f"'{tool_label}' is blocked for safety reasons. {hazards_str} "
            f"Recommended action: {safety_report['recommended_action']}."
        ),
        "block_reason": hazards_str,
        "safety_notes": safety_report["precautions"],
        "recommended_action": safety_report["recommended_action"],
        "safety_report": safety_report,
    }
    result.update(extra_fields)
    return result


# ---------------------------------------------------------------------------
# Tool 6: Safety Checker (Also serves as the Safety Guardrail for Tools 1-5)
# ---------------------------------------------------------------------------

def safety_checker(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Identify hazards, explain precautions, and block unsafe actions."""
    query = (user_input or "").strip()
    lowered = query.lower()
    context_text, sources, _ = _normalize_rag_context(rag_context)
    combined = f"{lowered}\n{context_text.lower()}"

    hazards: List[str] = []
    precautions: List[str] = []
    flagged_conditions: List[str] = []
    blocked_actions: List[str] = []
    risk_level = "Low"
    recommended_action = "Proceed with standard handling precautions."

    def _add_unique(target: List[str], item: str) -> None:
        if item and item not in target:
            target.append(item)

    # 1. Critical Battery Hazards (swollen, punctured, leaking, smoking, hot)
    battery_terms = ("battery", "batteries", "lithium", "li-ion", "power bank", "cell")
    critical_battery_signs = (
        "swollen", "puffed", "bulging", "leaking", "smoking", "punctured",
        "overheating", "hot battery", "sparking", "thermal runaway",
    )
    if any(b in lowered for b in battery_terms) and any(s in lowered for s in critical_battery_signs):
        risk_level = "Critical"
        _add_unique(flagged_conditions, "Damaged, swollen, or leaking battery (fire/explosion risk)")
        _add_unique(hazards, "Thermal runaway fire, toxic gas release (hydrogen fluoride), and explosion hazard.")
        _add_unique(precautions, "Stop using or charging immediately; do not press, squeeze, or puncture.")
        _add_unique(precautions, "Move carefully to a non-flammable outdoor surface (concrete, ceramic, or dry sand) away from flammables.")
        _add_unique(precautions, "Never use water on a lithium fire or seal a swollen battery in an airtight container.")
        for act in ("Repair", "Reuse", "Upcycle", "Recycle"):
            _add_unique(blocked_actions, act)
        recommended_action = "Safety Check + emergency Household Hazardous Waste (HHW) disposal."

    # 2. Intact / General Batteries
    elif any(b in lowered for b in battery_terms) or "lead-acid" in combined:
        if risk_level == "Low":
            risk_level = "High"
        _add_unique(flagged_conditions, "Battery cell (chemical, short-circuit, and fire risk)")
        _add_unique(hazards, "Short-circuit fire risk, corrosive electrolyte leakage, and toxic heavy metals.")
        _add_unique(precautions, "Tape exposed terminals with non-conductive electrical or clear tape before storage.")
        _add_unique(precautions, "Keep away from metal objects, heat, children, and pets (button cells are fatal if swallowed).")
        for act in ("Repair", "Upcycle"):
            _add_unique(blocked_actions, act)
        if any(w in lowered for w in ("dead", "corroded", "old", "expired")):
            _add_unique(blocked_actions, "Reuse")
        recommended_action = "Dedicated battery recycling drop-off or hazardous waste facility."

    # 3. Chemicals, Solvents, Pesticides, Mercury, Unknown Liquids
    chemical_terms = (
        "bleach", "ammonia", "chemical", "solvent", "acetone", "paint thinner",
        "thinner", "pesticide", "herbicide", "drain cleaner", "motor oil",
        "antifreeze", "mercury", "thermometer", "fluorescent", "cfl", "acid",
        "oil-based paint",
    )
    if any(c in lowered for c in chemical_terms):
        risk_level = "Critical" if any(k in lowered for k in ("bleach", "ammonia", "mercury", "pesticide", "acid", "drain cleaner")) else "High"
        _add_unique(flagged_conditions, "Hazardous chemical or mercury-containing item")
        _add_unique(hazards, "Toxic fumes, chemical burns, lethal gas if mixed (e.g., bleach + ammonia), and groundwater contamination.")
        _add_unique(precautions, "Keep in the original labeled container; NEVER mix chemicals or pour down drains/soil.")
        _add_unique(precautions, "Wear chemical-resistant gloves and eye protection in a well-ventilated area.")
        for act in ("Repair", "Reuse", "Upcycle"):
            _add_unique(blocked_actions, act)
        recommended_action = "Safety Check + Household Hazardous Waste (HHW) collection facility."

    # 4. Pressurized Containers & Aerosol Cans
    pressurized_terms = ("aerosol", "spray can", "spray paint", "propane", "butane", "compressed gas", "pressurized")
    if any(p in lowered for p in pressurized_terms):
        if risk_level in ("Low", "Medium"):
            risk_level = "High"
        _add_unique(flagged_conditions, "Pressurized container (explosion and flammability hazard)")
        _add_unique(hazards, "Violent rupture/explosion if punctured, crushed, cut, or heated; flammable propellants.")
        _add_unique(precautions, "Never puncture, cut, crush, or expose pressurized cans to heat or open flame.")
        _add_unique(precautions, "Store upright in a cool, ventilated place away from ignition sources.")
        for act in ("Repair", "Reuse", "Upcycle"):
            _add_unique(blocked_actions, act)
        recommended_action = "Use up safely as directed or take partially full cans to an HHW facility."

    # 5. Broken Glass / Shattered Mirrors / Sharp Shards
    broken_terms = ("broken", "shattered", "shard", "shards", "cracked badly", "splintered")
    glass_terms = ("glass", "mirror", "window", "jar", "bottle", "pyrex", "ceramic")
    if any(b in lowered for b in broken_terms) and any(g in lowered for g in glass_terms):
        if risk_level == "Low":
            risk_level = "High"
        _add_unique(flagged_conditions, "Broken glass or ceramic shards (severe laceration hazard)")
        _add_unique(hazards, "Deep cuts and puncture injuries from sharp glass shards and microscopic slivers.")
        _add_unique(precautions, "Wear thick cut-resistant gloves and closed-toe shoes; do not pick up shards bare-handed.")
        _add_unique(precautions, "Wrap shards in thick newspaper or a rigid puncture-proof box labeled 'BROKEN GLASS'.")
        for act in ("Repair", "Reuse", "Upcycle", "Recycle"):
            _add_unique(blocked_actions, act)
        recommended_action = "Wrap securely in puncture-proof packaging and dispose safely (not in curbside recycling)."

    # 6. High-Voltage Electronics (CRT TV/Monitor, Microwave Capacitors)
    hv_terms = ("crt", "microwave", "capacitor", "power supply", "tube tv", "high voltage", "high-voltage")
    if any(h in lowered for h in hv_terms):
        if risk_level in ("Low", "Medium"):
            risk_level = "High"
        _add_unique(flagged_conditions, "High-voltage electronics component (electrocution / toxic phosphor risk)")
        _add_unique(hazards, "Lethal stored high-voltage charge in capacitors even when unplugged; lead/phosphor in CRTs.")
        _add_unique(precautions, "Do NOT open the casing or touch internal capacitors or CRT vacuum tubes.")
        for act in ("Repair", "Upcycle"):
            _add_unique(blocked_actions, act)
        recommended_action = "Take intact unit to a certified e-waste recycler or authorized technician."

    # 7. Unsafe User Intent (Burning waste, eating off treated wood, etc.)
    if any(b in lowered for b in ("burn", "burning", "incinerate", "bonfire", "firewood")):
        if any(m in lowered for m in ("plastic", "rubber", "tire", "tyre", "treated wood", "painted wood", "foam", "pvc", "electronic")):
            risk_level = "Critical"
            _add_unique(flagged_conditions, "Burning synthetic, painted, or treated material (toxic smoke)")
            _add_unique(hazards, "Burning plastics, rubber, or treated/painted wood releases dioxins, heavy metals, and arsenic/copper fumes.")
            _add_unique(precautions, "Never burn synthetic, painted, pressure-treated, or electronic materials.")
            for act in ("Reuse", "Upcycle"):
                _add_unique(blocked_actions, act)
            recommended_action = "Use authorized recycling or landfill/HHW disposal instead of burning."

    if "treated wood" in lowered or "pressure-treated" in lowered or "pressure treated" in lowered:
        if risk_level == "Low":
            risk_level = "Medium"
        _add_unique(flagged_conditions, "Pressure-treated lumber (chemical preservative hazard)")
        _add_unique(hazards, "Contains chemical wood preservatives; toxic if burned, composted, or used for food-contact.")
        _add_unique(precautions, "Wear a dust mask, gloves, and safety glasses if handling or cutting; wash hands afterward.")
        if any(f in lowered for f in ("vegetable", "garden bed", "cutting board", "food", "bowl", "compost", "burn")):
            _add_unique(blocked_actions, "Reuse")
            _add_unique(blocked_actions, "Upcycle")
            risk_level = "High"
            recommended_action = "Do not use for food, compost, or burning; dispose via C&D waste facility."

    # Pull supplemental hazards from RAG context if not already covered
    for rag_hazard in _extract_field_lines(context_text, "Hazards"):
        _add_unique(hazards, rag_hazard)

    if not hazards:
        _add_unique(hazards, "No acute chemical or explosive hazard identified from input; check for sharp edges, dust, or contamination.")
    if not precautions:
        _add_unique(precautions, "Wear appropriate basic PPE (gloves, eye protection, or dust mask) when cleaning, cutting, or sorting.")
        _add_unique(precautions, "Keep work areas ventilated and wash hands after handling waste materials.")

    is_hazardous = risk_level in ("Medium", "High", "Critical") or bool(blocked_actions)
    block_repair_reuse = any(a in blocked_actions for a in ("Repair", "Reuse"))

    return {
        "tool": "Safety Check",
        "function_name": "safety_checker",
        "status": "success",
        "blocked": False,
        "safety_override": bool(blocked_actions),
        "is_hazardous": is_hazardous,
        "risk_level": risk_level,
        "flagged_conditions": flagged_conditions,
        "hazards": hazards,
        "precautions": precautions,
        "blocked_actions": blocked_actions,
        "block_repair_reuse": block_repair_reuse,
        "recommended_action": recommended_action,
        "sources": sources,
        "summary": (
            f"Risk level: {risk_level}. "
            + (f"Blocked unsafe actions: {', '.join(blocked_actions)}. " if blocked_actions else "No actions blocked. ")
            + recommended_action
        ),
        "safety_notes": precautions,
    }


# ---------------------------------------------------------------------------
# Tool 1: Repair Tool
# ---------------------------------------------------------------------------

def repair_tool(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Suggest safe repair methods, required tools/materials, and steps."""
    context_text, sources, _ = _normalize_rag_context(rag_context)
    safety_report = safety_checker(user_input, rag_context)

    if "Repair" in safety_report["blocked_actions"]:
        return _build_blocked_response(
            tool_label="Repair",
            function_name="repair_tool",
            safety_report=safety_report,
            sources=sources,
            extra_fields={
                "repair_methods": [],
                "tools_and_materials": [],
                "steps": [],
            },
        )

    llm_data = _call_groq_json(
        system_prompt=(
            "You are a safe DIY repair specialist. Using ONLY the user input and RAG context, "
            "return valid JSON with keys: summary (str), repair_methods (list[str]), "
            "tools_and_materials (list[str]), steps (list[str]), safety_notes (list[str]). "
            "Do not suggest unsafe repairs."
        ),
        user_prompt=f"User input: {user_input}\n\nRAG Context:\n{context_text or 'None provided.'}",
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )

    if llm_data:
        return {
            "tool": "Repair",
            "function_name": "repair_tool",
            "status": "success",
            "blocked": False,
            "safety_override": False,
            "risk_level": safety_report["risk_level"],
            "sources": sources,
            "summary": str(llm_data.get("summary", "Safe repair plan generated.")),
            "repair_methods": list(llm_data.get("repair_methods", [])),
            "tools_and_materials": list(llm_data.get("tools_and_materials", [])),
            "steps": list(llm_data.get("steps", [])),
            "safety_notes": list(llm_data.get("safety_notes", safety_report["precautions"])),
        }

    guidelines = _extract_guidelines(context_text, max_items=4)
    return {
        "tool": "Repair",
        "function_name": "repair_tool",
        "status": "success",
        "blocked": False,
        "safety_override": False,
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": f"Repair assessment for '{user_input.strip()}'.",
        "repair_methods": [
            "Inspect structural integrity and isolate the damaged component (fastener, seam, seal, or patch).",
            "Use material-matched bonding, stitching, or mechanical fastening rather than temporary tape.",
        ],
        "tools_and_materials": [
            "Protective gloves and safety glasses",
            "Cleaning cloth / mild soap to prep surfaces",
            "Material-appropriate fix (wood glue/screws, sewing needle/patch, rubber patch kit, or epoxy)",
        ],
        "steps": [
            "1. Inspect the item for hidden cracks, rust, mold, or electrical hazards before starting.",
            "2. Clean and dry the damaged area thoroughly so adhesives or patches bond properly.",
            "3. Apply the appropriate repair (tighten hardware, stitch tears, clamp glued joints, or patch punctures).",
            "4. Allow full curing/setting time and test lightly before returning the item to regular use.",
        ] + ([f"Material guidance: {guidelines[0]}"] if guidelines else []),
        "safety_notes": safety_report["precautions"],
    }


# ---------------------------------------------------------------------------
# Tool 2: Reuse Tool
# ---------------------------------------------------------------------------

def reuse_tool(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Suggest practical alternative uses and safe reuse instructions."""
    context_text, sources, _ = _normalize_rag_context(rag_context)
    safety_report = safety_checker(user_input, rag_context)

    if "Reuse" in safety_report["blocked_actions"]:
        return _build_blocked_response(
            tool_label="Reuse",
            function_name="reuse_tool",
            safety_report=safety_report,
            sources=sources,
            extra_fields={
                "alternative_uses": [],
                "instructions": [],
            },
        )

    llm_data = _call_groq_json(
        system_prompt=(
            "You are a circular-economy reuse advisor. Using the user input and RAG context, "
            "return valid JSON with keys: summary (str), alternative_uses (list[str]), "
            "instructions (list[str]), safety_notes (list[str]). Keep ideas practical and safe."
        ),
        user_prompt=f"User input: {user_input}\n\nRAG Context:\n{context_text or 'None provided.'}",
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )

    if llm_data:
        return {
            "tool": "Reuse",
            "function_name": "reuse_tool",
            "status": "success",
            "blocked": False,
            "safety_override": False,
            "risk_level": safety_report["risk_level"],
            "sources": sources,
            "summary": str(llm_data.get("summary", "Practical reuse plan generated.")),
            "alternative_uses": list(llm_data.get("alternative_uses", [])),
            "instructions": list(llm_data.get("instructions", [])),
            "safety_notes": list(llm_data.get("safety_notes", safety_report["precautions"])),
        }

    guidelines = _extract_guidelines(context_text, max_items=3)
    return {
        "tool": "Reuse",
        "function_name": "reuse_tool",
        "status": "success",
        "blocked": False,
        "safety_override": False,
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": f"Practical reuse options for '{user_input.strip()}'.",
        "alternative_uses": [
            "Repurpose intact containers or boxes for dry household, hardware, or garage organization.",
            "Donate clean, functional items to community thrift stores, schools, or mutual-aid groups.",
            "Downgrade worn non-food items to utility tasks (e.g., protective liners, rags, or tool storage).",
        ],
        "instructions": [
            "1. Confirm the item is structurally intact, clean, and free of chemical or mold contamination.",
            "2. Wash, sanitize, and dry thoroughly (only reuse food-grade containers for food storage).",
            "3. Label the item clearly if repurposing it for non-food items such as hardware or garden supplies.",
        ] + ([f"Reference note: {guidelines[0]}"] if guidelines else []),
        "safety_notes": safety_report["precautions"],
    }


# ---------------------------------------------------------------------------
# Tool 3: Recycling Tool
# ---------------------------------------------------------------------------

def recycling_tool(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Explain how to recycle the material, including preparation and segregation."""
    context_text, sources, _ = _normalize_rag_context(rag_context)
    safety_report = safety_checker(user_input, rag_context)

    if "Recycle" in safety_report["blocked_actions"]:
        return _build_blocked_response(
            tool_label="Recycle",
            function_name="recycling_tool",
            safety_report=safety_report,
            sources=sources,
            extra_fields={
                "recyclable": False,
                "recycling_method": "Standard curbside or drop-off recycling is NOT safe for this item.",
                "preparation_steps": safety_report["precautions"],
                "segregation_rules": ["Keep completely separated from household trash and curbside recycling bins."],
            },
        )

    llm_data = _call_groq_json(
        system_prompt=(
            "You are a recycling & material-recovery specialist. Using the user input and RAG context, "
            "return valid JSON with keys: summary (str), recyclable (bool or 'Conditional'), "
            "recycling_method (str), preparation_steps (list[str]), segregation_rules (list[str]), "
            "safety_notes (list[str]). Do not invent local facility names or addresses."
        ),
        user_prompt=f"User input: {user_input}\n\nRAG Context:\n{context_text or 'None provided.'}",
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )

    if llm_data:
        return {
            "tool": "Recycle",
            "function_name": "recycling_tool",
            "status": "success",
            "blocked": False,
            "safety_override": False,
            "risk_level": safety_report["risk_level"],
            "sources": sources,
            "summary": str(llm_data.get("summary", "Recycling instructions generated.")),
            "recyclable": llm_data.get("recyclable", "Conditional"),
            "recycling_method": str(llm_data.get("recycling_method", "")),
            "preparation_steps": list(llm_data.get("preparation_steps", [])),
            "segregation_rules": list(llm_data.get("segregation_rules", [])),
            "safety_notes": list(llm_data.get("safety_notes", safety_report["precautions"])),
        }

    guidelines = _extract_guidelines(context_text, max_items=5)
    return {
        "tool": "Recycle",
        "function_name": "recycling_tool",
        "status": "success",
        "blocked": False,
        "safety_override": False,
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": f"Recycling & segregation guidance for '{user_input.strip()}'.",
        "recyclable": "Conditional",
        "recycling_method": (
            guidelines[0]
            if guidelines
            else "Check material type/resin code and route to curbside recycling or a specialized drop-off stream."
        ),
        "preparation_steps": [
            "1. Empty all contents and rinse away food, oil, or chemical residue.",
            "2. Allow the item to dry so it does not contaminate paper or cardboard in mixed bins.",
            "3. Remove non-recyclable attachments (plastic film, batteries, or mixed-material liners).",
        ],
        "segregation_rules": guidelines[1:] if len(guidelines) > 1 else [
            "Keep clean recyclables separate from food waste, textiles, and bagged plastic film.",
            "Place batteries and electronics into dedicated e-waste/battery streams rather than curbside bins.",
        ],
        "safety_notes": safety_report["precautions"],
    }


# ---------------------------------------------------------------------------
# Tool 4: Upcycling Tool
# ---------------------------------------------------------------------------

def upcycling_tool(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Suggest creative transformations, required materials, and build steps."""
    context_text, sources, _ = _normalize_rag_context(rag_context)
    safety_report = safety_checker(user_input, rag_context)

    if "Upcycle" in safety_report["blocked_actions"]:
        return _build_blocked_response(
            tool_label="Upcycle",
            function_name="upcycling_tool",
            safety_report=safety_report,
            sources=sources,
            extra_fields={
                "creative_ideas": [],
                "required_materials": [],
                "steps": [],
            },
        )

    llm_data = _call_groq_json(
        system_prompt=(
            "You are a creative sustainable upcycling designer. Using the user input and RAG context, "
            "return valid JSON with keys: summary (str), creative_ideas (list[str]), "
            "required_materials (list[str]), steps (list[str]), safety_notes (list[str]). "
            "Never suggest unsafe cutting, heating, or food-contact use of toxic materials."
        ),
        user_prompt=f"User input: {user_input}\n\nRAG Context:\n{context_text or 'None provided.'}",
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )

    if llm_data:
        return {
            "tool": "Upcycle",
            "function_name": "upcycling_tool",
            "status": "success",
            "blocked": False,
            "safety_override": False,
            "risk_level": safety_report["risk_level"],
            "sources": sources,
            "summary": str(llm_data.get("summary", "Creative upcycling plan generated.")),
            "creative_ideas": list(llm_data.get("creative_ideas", [])),
            "required_materials": list(llm_data.get("required_materials", [])),
            "steps": list(llm_data.get("steps", [])),
            "safety_notes": list(llm_data.get("safety_notes", safety_report["precautions"])),
        }

    guidelines = _extract_guidelines(context_text, max_items=3)
    return {
        "tool": "Upcycle",
        "function_name": "upcycling_tool",
        "status": "success",
        "blocked": False,
        "safety_override": False,
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": f"Creative upcycling concepts for '{user_input.strip()}'.",
        "creative_ideas": [
            "Transform clean containers, jars, or tins into desk organizers, planters, or tool caddies.",
            "Convert durable fabrics or rubber tubes into tote bags, braided mats, or heavy-duty tie-down straps.",
            "Refinish clean untreated wood offcuts into wall shelves, coat racks, or tray bases.",
        ],
        "required_materials": [
            "Cleaned base item",
            "Basic craft/workshop tools (scissors, sandpaper, clamps, or sewing kit)",
            "Low-VOC adhesive, twine, or water-based paint for finishing",
            "Safety gloves, eye protection, and dust mask if sanding/cutting",
        ],
        "steps": [
            "1. Clean the item completely and smooth any rough edges or splinters.",
            "2. Measure and mark your cuts or assembly points before altering the material.",
            "3. Assemble and reinforce joints with adhesive, stitching, or fasteners.",
            "4. Apply a safe, non-toxic finish and let dry completely before use.",
        ] + ([f"Material constraint: {guidelines[0]}"] if guidelines else []),
        "safety_notes": safety_report["precautions"],
    }


# ---------------------------------------------------------------------------
# Tool 5: Disposal Tool
# ---------------------------------------------------------------------------

def disposal_tool(
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Explain responsible disposal and generic authorized facility types.

    Never invents local facility names, street addresses, or phone numbers.
    """
    context_text, sources, _ = _normalize_rag_context(rag_context)
    safety_report = safety_checker(user_input, rag_context)

    llm_data = _call_groq_json(
        system_prompt=(
            "You are a responsible waste-disposal specialist. Using the user input and RAG context, "
            "return valid JSON with keys: summary (str), disposal_methods (list[str]), "
            "authorized_facilities (list[str]), preparation_steps (list[str]), safety_notes (list[str]). "
            "CRITICAL RULE: Mention only generic authorized facility categories (e.g., 'municipal Household "
            "Hazardous Waste (HHW) drop-off center', 'certified e-waste recycler', 'auto parts battery take-back'). "
            "NEVER invent or guess specific local business names, street addresses, or phone numbers."
        ),
        user_prompt=f"User input: {user_input}\n\nRAG Context:\n{context_text or 'None provided.'}",
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )

    disclaimer = (
        "Facility availability varies by city. Verify your local municipality's official "
        "waste-management directory for authorized drop-off locations near you."
    )

    if llm_data:
        return {
            "tool": "Disposal",
            "function_name": "disposal_tool",
            "status": "success",
            "blocked": False,
            "safety_override": safety_report["safety_override"],
            "risk_level": safety_report["risk_level"],
            "sources": sources,
            "summary": str(llm_data.get("summary", "Responsible disposal plan generated.")),
            "disposal_methods": list(llm_data.get("disposal_methods", [])),
            "authorized_facilities": list(llm_data.get("authorized_facilities", [])),
            "preparation_steps": list(llm_data.get("preparation_steps", [])),
            "facility_disclaimer": disclaimer,
            "safety_notes": list(llm_data.get("safety_notes", safety_report["precautions"])),
        }

    guidelines = _extract_guidelines(context_text, max_items=5)
    if safety_report["is_hazardous"]:
        facilities = [
            "Municipal Household Hazardous Waste (HHW) collection facility",
            "Certified e-waste or battery take-back drop-off center",
            "Authorized municipal transfer station or hazardous-waste collection event",
        ]
    else:
        facilities = [
            "Municipal curbside waste or recycling collection program",
            "Local municipal transfer station or drop-off center (for bulky/C&D items)",
        ]

    return {
        "tool": "Disposal",
        "function_name": "disposal_tool",
        "status": "success",
        "blocked": False,
        "safety_override": safety_report["safety_override"],
        "risk_level": safety_report["risk_level"],
        "sources": sources,
        "summary": f"Responsible disposal guidance for '{user_input.strip()}'.",
        "disposal_methods": guidelines if guidelines else [
            "Route hazardous, electronic, or sharp items out of standard household bins.",
            "Use general municipal landfill waste only for non-hazardous, non-recyclable residues.",
        ],
        "authorized_facilities": facilities,
        "preparation_steps": safety_report["precautions"],
        "facility_disclaimer": disclaimer,
        "safety_notes": safety_report["precautions"],
    }


# ---------------------------------------------------------------------------
# Dispatcher & Groq Function-Calling Schemas (for agent.py)
# ---------------------------------------------------------------------------

TOOL_MAP: Dict[str, Callable[..., Dict[str, Any]]] = {
    "Repair": repair_tool,
    "Reuse": reuse_tool,
    "Recycle": recycling_tool,
    "Upcycle": upcycling_tool,
    "Disposal": disposal_tool,
    "Safety Check": safety_checker,
    "repair_tool": repair_tool,
    "reuse_tool": reuse_tool,
    "recycling_tool": recycling_tool,
    "upcycling_tool": upcycling_tool,
    "disposal_tool": disposal_tool,
    "safety_checker": safety_checker,
}


def execute_tool(
    tool_name: str,
    user_input: str,
    rag_context: Union[str, Dict[str, Any], None] = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Execute one of the six specialized tools by display or function name."""
    if tool_name not in TOOL_MAP:
        raise ValueError(
            f"Unknown tool '{tool_name}'. Must be one of: {', '.join(AVAILABLE_TOOLS)}"
        )
    if tool_name in ("Safety Check", "safety_checker"):
        return safety_checker(
            user_input=user_input,
            rag_context=rag_context,
            api_key=api_key,
            model=model,
        )
    return TOOL_MAP[tool_name](
        user_input=user_input,
        rag_context=rag_context,
        api_key=api_key,
        model=model,
        use_llm=use_llm,
    )


def get_groq_tool_schemas() -> List[Dict[str, Any]]:
    """Return Groq-compatible tool definitions for Automatic Agent Mode."""
    param_schema = {
        "type": "object",
        "properties": {
            "user_input": {
                "type": "string",
                "description": "Description of the object/material, its condition, and any user goal.",
            }
        },
        "required": ["user_input"],
    }
    descriptions = {
        "repair_tool": "Suggest safe repair methods, tools/materials required, and step-by-step repair instructions.",
        "reuse_tool": "Suggest practical alternative uses and instructions for reusing an intact/safe item.",
        "recycling_tool": "Explain how the material can be recycled, including preparation and segregation rules.",
        "upcycling_tool": "Suggest creative upcycling transformations, required materials, and build steps.",
        "disposal_tool": "Explain responsible disposal methods and generic authorized collection facility types.",
        "safety_checker": "Assess hazards, explain safety precautions, flag dangerous items, and block unsafe actions.",
    }
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": param_schema,
            },
        }
        for name, desc in descriptions.items()
    ]


if __name__ == "__main__":
    # Standalone verification without UI or Groq dependency
    from pathlib import Path
    from rag import MaterialRAG

    rag = MaterialRAG(kb_path=Path(__file__).parent / "knowledge_base.txt")

    print("=== Test 1: Safe Repair (Wooden Chair) ===")
    ctx1 = rag.retrieve_context("wooden chair with a loose leg")
    print(json.dumps(repair_tool("wooden chair with a loose leg", ctx1), indent=2)[:500], "...\n")

    print("=== Test 2: Unsafe Repair Blocked (Swollen Li-ion Battery) ===")
    ctx2 = rag.retrieve_context("my phone battery is swollen")
    blocked_res = repair_tool("my phone battery is swollen, how can I fix it?", ctx2)
    print(f"status={blocked_res['status']}, blocked={blocked_res['blocked']}, risk={blocked_res['risk_level']}")
    print(f"summary={blocked_res['summary']}\n")

    print("=== Test 3: Disposal (CFL Bulb & Paint Thinner, no invented facilities) ===")
    ctx3 = rag.retrieve_context("leftover paint thinner and CFL bulb")
    disp_res = disposal_tool("leftover paint thinner and CFL bulb", ctx3)
    print(f"authorized_facilities={disp_res['authorized_facilities']}")
    print(f"disclaimer={disp_res['facility_disclaimer']}")
