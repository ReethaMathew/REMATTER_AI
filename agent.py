"""Agent orchestration module for ReMatter AI.

Implements two operating modes:
- Mode A (`run_automatic_mode`): Analyses input, identifies object/material/goal,
  retrieves RAG context, asks clarification questions when ambiguous, selects
  and executes the best specialized tool (via Groq tool calling with structured
  fallback), and synthesizes a grounded explanation and action plan.
- Mode B (`run_manual_mode`): Executes the user-selected tool with RAG context,
  honoring the user's choice unless a safety restriction requires overriding it.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv

try:
    import groq as groq_sdk
    from groq import Groq
except ImportError:
    groq_sdk = None  # type: ignore[assignment]
    Groq = None  # type: ignore[assignment]

from rag import MaterialRAG
from tools import (
    DEFAULT_GROQ_MODEL,
    GroqIntegrationError,
    check_model_tool_calling_support,
    classify_groq_exception,
    execute_tool,
    get_groq_api_key,
    get_groq_tool_schemas,
    redact_api_key,
    safety_checker,
)

load_dotenv()
logger = logging.getLogger(__name__)


# Mapping between display tool names and canonical function names
LABEL_TO_FUNC: Dict[str, str] = {
    "Repair": "repair_tool",
    "Reuse": "reuse_tool",
    "Recycle": "recycling_tool",
    "Upcycle": "upcycling_tool",
    "Disposal": "disposal_tool",
    "Safety Check": "safety_checker",
}

FUNC_TO_LABEL: Dict[str, str] = {v: k for k, v in LABEL_TO_FUNC.items()}

KNOWN_OBJECTS = (
    "battery", "power bank", "phone", "smartphone", "laptop", "tablet",
    "charger", "cable", "monitor", "tv", "microwave", "printer", "chair",
    "table", "desk", "pallet", "lumber", "board", "bottle", "jar", "jug",
    "container", "wrapper", "bag", "box", "pizza box", "newspaper",
    "cardboard", "receipt", "mirror", "window", "mug", "can", "pan", "pot",
    "wire", "tire", "tyre", "inner tube", "hose", "mat", "shirt", "t-shirt",
    "jeans", "jacket", "shoes", "towel", "bulb", "thermometer", "spray can",
    "aerosol", "paint", "bleach", "ammonia", "solvent", "oil",
)

MATERIAL_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Plastic": ("plastic", "pet", "hdpe", "pvc", "ldpe", "styrofoam", "polystyrene", "polypropylene"),
    "Wood": ("wood", "wooden", "lumber", "timber", "plywood", "mdf", "pallet", "sawdust"),
    "Paper": ("paper", "cardboard", "newspaper", "magazine", "pizza box", "carton", "receipt"),
    "Glass": ("glass", "mirror", "pyrex", "window pane", "shard"),
    "Metal": ("metal", "aluminum", "aluminium", "steel", "tin", "copper", "iron", "brass"),
    "Rubber": ("rubber", "tire", "tyre", "inner tube", "silicone", "yoga mat"),
    "Clothes and Textiles": ("cloth", "clothes", "textile", "fabric", "cotton", "wool", "polyester", "shirt", "jeans"),
    "Electronic Waste": ("electronic", "e-waste", "smartphone", "laptop", "phone", "charger", "circuit", "crt", "microwave"),
    "Batteries": ("battery", "batteries", "lithium", "li-ion", "alkaline", "lead-acid", "button cell"),
    "Chemicals and Hazardous Substances": ("chemical", "bleach", "ammonia", "solvent", "paint", "thinner", "pesticide", "mercury", "aerosol", "propane"),
}


def normalize_tool_name(tool_name: str) -> Tuple[str, str]:
    """Return `(function_name, display_label)` for any valid tool name."""
    cleaned = (tool_name or "").strip()
    lowered = cleaned.lower()
    aliases = {
        "repair": ("repair_tool", "Repair"),
        "repair_tool": ("repair_tool", "Repair"),
        "reuse": ("reuse_tool", "Reuse"),
        "reuse_tool": ("reuse_tool", "Reuse"),
        "recycle": ("recycling_tool", "Recycle"),
        "recycling": ("recycling_tool", "Recycle"),
        "recycling_tool": ("recycling_tool", "Recycle"),
        "upcycle": ("upcycling_tool", "Upcycle"),
        "upcycling": ("upcycling_tool", "Upcycle"),
        "upcycling_tool": ("upcycling_tool", "Upcycle"),
        "disposal": ("disposal_tool", "Disposal"),
        "dispose": ("disposal_tool", "Disposal"),
        "disposal_tool": ("disposal_tool", "Disposal"),
        "safety check": ("safety_checker", "Safety Check"),
        "safety": ("safety_checker", "Safety Check"),
        "safety_checker": ("safety_checker", "Safety Check"),
    }
    if lowered not in aliases:
        raise ValueError(
            f"Unsupported tool '{tool_name}'. Valid options: {', '.join(LABEL_TO_FUNC.keys())}"
        )
    return aliases[lowered]


class ReMatterAgent:
    """Coordinates RAG retrieval, safety prioritization, and Groq tool calling."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        kb_path: Union[str, Path] = Path(__file__).parent / "knowledge_base.txt",
        rag: Optional[MaterialRAG] = None,
        client: Any = None,
    ) -> None:
        self.api_key = get_groq_api_key(api_key)
        self.model = (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()
        self.rag = rag or MaterialRAG(kb_path=kb_path)
        self.model_support = check_model_tool_calling_support(self.model)

        if client is not None:
            self.client = client
        elif Groq is not None and self.api_key:
            self.client = Groq(api_key=self.api_key)
        else:
            self.client = None

    def validate_groq_setup(self, verify_live: bool = False) -> Dict[str, Any]:
        """Validate API key presence, model availability, and tool-calling support."""
        if self.client is None:
            return {
                "ok": False,
                "api_key_configured": bool(self.api_key),
                "model": self.model,
                "supported": self.model_support.get("supported"),
                "error_type": "missing_api_key",
                "message": (
                    "No Groq API key is configured. Add GROQ_API_KEY to .env or enter one "
                    "for this session. Deterministic local RAG mode remains available."
                ),
            }

        support = check_model_tool_calling_support(
            model_name=self.model,
            client=self.client,
            verify_live=verify_live,
            api_key=self.api_key,
        )
        self.model_support = support
        ok = support.get("supported") is not False and support.get("error_type") is None
        return {
            "ok": ok,
            "api_key_configured": True,
            "model": self.model,
            "supported": support.get("supported"),
            "available": support.get("available"),
            "error_type": support.get("error_type"),
            "message": support.get("message", ""),
        }

    # ------------------------------------------------------------------
    # Input Analysis & Clarification Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _combine_with_history(
        user_input: str,
        chat_history: Optional[List[Dict[str, str]]],
    ) -> str:
        """Merge prior user turns in an ongoing clarification thread."""
        current = (user_input or "").strip()
        if not chat_history:
            return current

        prior_user_msgs = [
            msg.get("content", "").strip()
            for msg in chat_history
            if msg.get("role") == "user" and msg.get("content", "").strip()
        ]
        # Avoid duplicating current input if caller already appended it to chat_history
        if prior_user_msgs and prior_user_msgs[-1] == current:
            prior_user_msgs = prior_user_msgs[:-1]

        recent_context = prior_user_msgs[-2:]
        if not recent_context:
            return current
        return " | ".join(recent_context + [current])

    @staticmethod
    def _extract_item_metadata(
        text: str,
        rag_payload: Dict[str, Any],
    ) -> Dict[str, str]:
        """Identify object, material, condition, and user goal without inventing facts."""
        lowered = text.lower()

        detected_object = "Unknown object"
        for obj in sorted(KNOWN_OBJECTS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(obj)}s?\b", lowered):
                detected_object = obj
                break

        detected_material = "Unknown"
        for mat_name, keywords in MATERIAL_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in keywords):
                detected_material = mat_name
                break

        if detected_material == "Unknown" and rag_payload.get("found"):
            top_doc = rag_payload["documents"][0]
            detected_material = top_doc.get("category", "Unknown")

        condition_patterns = [
            ("swollen / damaged", ("swollen", "puffed", "bulging", "leaking", "smoking", "punctured", "hot")),
            ("minor damage / repairable", ("loose", "torn", "ripped", "missing button", "wobbly", "chipped", "scratched", "rusty", "dead")),
            ("broken / shattered", ("broken", "shattered", "cracked", "splintered", "snapped")),
            ("soiled / greasy", ("greasy", "dirty", "stained", "moldy", "wet", "soaked")),
            ("empty / used", ("empty", "old", "used", "leftover", "expired", "worn")),
            ("intact / clean", ("intact", "clean", "working", "good condition", "unopened")),
        ]
        condition = "unspecified"
        for label, cues in condition_patterns:
            if any(c in lowered for c in cues):
                condition = label
                break

        goal_patterns = [
            ("safety check", ("safe", "safety", "hazard", "dangerous", "toxic", "risk")),
            ("repair", ("repair", "fix", "mend", "patch", "glue", "sew", "restore")),
            ("upcycle", ("upcycle", "craft", "transform", "turn into", "diy project", "make into", "creative idea", "creative")),
            ("reuse", ("reuse", "repurpose", "donate", "use again", "another use")),
            ("recycle", ("recycle", "recyclable", "recycling", "bin", "sort")),
            ("dispose", ("dispose", "disposal", "throw away", "get rid", "discard", "trash", "dump")),
        ]
        goal = "unspecified"
        for label, cues in goal_patterns:
            if any(c in lowered for c in cues):
                goal = label
                break

        return {
            "object": detected_object,
            "material": detected_material,
            "condition": condition,
            "goal": goal,
        }

    @staticmethod
    def _needs_clarification(
        combined_input: str,
        meta: Dict[str, str],
        rag_payload: Dict[str, Any],
        safety_report: Dict[str, Any],
        has_history: bool,
    ) -> Optional[str]:
        """Return a clarification question if input is too ambiguous to act safely."""
        # Safety emergencies must NEVER be delayed by clarification questions
        if safety_report.get("risk_level") in ("High", "Critical") or safety_report.get("blocked_actions"):
            return None

        cleaned = combined_input.strip()
        if not cleaned:
            return "Please describe the object or material, its current condition, and what you would like to do with it."

        if not rag_payload.get("found") and meta["material"] == "Unknown" and meta["object"] == "Unknown object":
            return (
                "I could not identify a specific material or object from your message. "
                "Could you tell me what material it is made of (e.g., plastic, wood, metal, glass, electronics, battery) "
                "and its current condition?"
            )

        # If this is the first turn and both condition and goal are missing, clarify
        if not has_history and meta["condition"] == "unspecified" and meta["goal"] == "unspecified":
            item_label = meta["object"] if meta["object"] != "Unknown object" else meta["material"]
            return (
                f"To recommend the best action for your {item_label}, could you clarify: "
                "1) What is its current condition (intact, damaged/torn, dirty, or expired)? "
                "2) What is your goal (repair, reuse, upcycle, recycle, or dispose)?"
            )

        return None

    # ------------------------------------------------------------------
    # Tool Selection (Groq Tool Calling + Structured Fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _select_tool_deterministic(
        meta: Dict[str, str],
        safety_report: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Reliable rule-based tool selection grounded in goal, condition, and safety."""
        if safety_report.get("risk_level") in ("High", "Critical") or safety_report.get("blocked_actions"):
            if meta["goal"] == "dispose" and safety_report.get("risk_level") != "Critical":
                return (
                    "disposal_tool",
                    "Hazardous item with a disposal goal; providing safe authorized disposal instructions.",
                )
            return (
                "safety_checker",
                f"Safety takes priority ({safety_report['risk_level']} risk): "
                + ("; ".join(safety_report.get("flagged_conditions", [])) or "hazard detected."),
            )

        goal_map = {
            "safety check": ("safety_checker", "User asked about safety, hazards, or risks."),
            "repair": ("repair_tool", "User wants to fix or restore a damaged item."),
            "upcycle": ("upcycling_tool", "User wants to creatively transform the item."),
            "reuse": ("reuse_tool", "User wants practical alternative uses or donation guidance."),
            "recycle": ("recycling_tool", "User wants recycling and sorting instructions."),
            "dispose": ("disposal_tool", "User wants responsible disposal guidance."),
        }
        if meta["goal"] in goal_map:
            return goal_map[meta["goal"]]

        condition = meta["condition"]
        if condition == "minor damage / repairable":
            return ("repair_tool", "Item has minor repairable damage; repair extends its useful life.")
        if condition == "broken / shattered":
            return ("disposal_tool", "Item is broken/shattered; recommending safe disposal.")
        if condition == "soiled / greasy":
            return ("disposal_tool", "Soiled/greasy materials often cannot be recycled; recommending safe disposal.")
        if condition == "intact / clean":
            return ("reuse_tool", "Item is intact and clean; reuse is the highest-value circular option.")
        return ("recycling_tool", "Item is used/empty; providing recycling preparation and segregation steps.")

    def _select_tool_with_groq(
        self,
        combined_input: str,
        rag_payload: Dict[str, Any],
        meta: Dict[str, str],
        safety_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Use Groq function/tool calling (with structured fallback) to choose the tool."""
        assert self.client is not None

        if self.model_support.get("supported") is False:
            raise GroqIntegrationError(
                self.model_support.get("error_type") or "unsupported_tool_calling",
                str(self.model_support.get("message")),
            )

        system_prompt = (
            "You are ReMatter AI, an intelligent material analysis agent.\n"
            "Analyze the user's object, material, condition, and goal using ONLY the provided RAG context.\n"
            "Rules:\n"
            "1. Safety takes top priority: if the item is hazardous (swollen battery, chemical mix, "
            "high-voltage CRT/microwave, pressurized can, broken glass shards), call `safety_checker` "
            "(or `disposal_tool` only for safe disposal of non-critical items).\n"
            "2. NEVER suggest repairing swollen batteries, mixing chemicals, or unsafe electrical repairs.\n"
            "3. NEVER invent material properties or local facility names.\n"
            "4. If the user's item condition and goal are both too vague to pick an action safely, "
            "do NOT call a tool—ask one concise clarification question instead.\n"
            "5. Otherwise, call exactly ONE tool from: repair_tool, reuse_tool, recycling_tool, "
            "upcycling_tool, disposal_tool, safety_checker."
        )
        user_prompt = (
            f"User request: {combined_input}\n\n"
            f"Preliminary safety check: risk_level={safety_report['risk_level']}, "
            f"blocked_actions={safety_report['blocked_actions']}\n\n"
            f"Retrieved RAG Knowledge:\n{rag_payload.get('context') or 'No matching documents found.'}"
        )

        # Attempt 1: Native Groq tool/function calling
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                tools=get_groq_tool_schemas(),
                tool_choice="auto",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                chosen_fn = tool_calls[0].function.name
                if chosen_fn in FUNC_TO_LABEL:
                    return {
                        "action": "tool",
                        "selected_tool": chosen_fn,
                        "reason": f"Groq tool-calling agent selected `{chosen_fn}` based on input and RAG context.",
                    }
            # Model responded without calling a tool -> treat as clarification if meaningful
            text_reply = (msg.content or "").strip()
            if text_reply and "?" in text_reply:
                return {"action": "clarify", "question": text_reply}
        except Exception as exc:
            err = classify_groq_exception(exc, api_key=self.api_key, model=self.model)
            logger.warning("Groq tool-calling call failed (%s): %s", err.error_type, err)
            if err.error_type != "unsupported_tool_calling":
                raise err from exc

        # Attempt 2: Structured JSON selection fallback only if tool_calls unsupported
        try:
            json_prompt = (
                "Select the single best tool for the request below and return valid JSON with keys: "
                "object (str), material (str), goal (str), selected_tool (one of: repair_tool, reuse_tool, "
                "recycling_tool, upcycling_tool, disposal_tool, safety_checker), reason (str), "
                "needs_clarification (bool), clarification_question (str or null)."
            )
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": json_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            if parsed.get("needs_clarification") and parsed.get("clarification_question"):
                return {"action": "clarify", "question": str(parsed["clarification_question"])}
            chosen_fn = str(parsed.get("selected_tool", ""))
            if chosen_fn in FUNC_TO_LABEL:
                return {
                    "action": "tool",
                    "selected_tool": chosen_fn,
                    "reason": str(parsed.get("reason", f"Selected `{chosen_fn}` via structured reasoning.")),
                    "object": parsed.get("object"),
                    "material": parsed.get("material"),
                    "goal": parsed.get("goal"),
                }
        except Exception as exc:
            err = classify_groq_exception(exc, api_key=self.api_key, model=self.model)
            logger.warning("Groq JSON fallback failed (%s): %s", err.error_type, err)
            raise err from exc

        # Attempt 3: Deterministic fallback if response returned no valid tool
        fn_name, reason = self._select_tool_deterministic(meta, safety_report)
        return {"action": "tool", "selected_tool": fn_name, "reason": reason}

    # ------------------------------------------------------------------
    # Step 7: Final Answer Synthesis (Grounded in Tool Result + RAG)
    # ------------------------------------------------------------------

    def _synthesize_final_answer(
        self,
        user_input: str,
        meta: Dict[str, str],
        selected_tool: str,
        reason: str,
        rag_payload: Dict[str, Any],
        tool_result: Dict[str, Any],
        safety_override: bool = False,
        api_error_holder: Optional[Dict[str, str]] = None,
    ) -> str:
        """Combine tool output and RAG context into a clear explanation & action plan."""
        if self.client is not None and not api_error_holder:
            try:
                system_prompt = (
                    "You are ReMatter AI. Present a clear, helpful explanation and step-by-step action plan "
                    "based strictly on the Tool Result and Retrieved RAG Context.\n"
                    "STRICT RULES:\n"
                    "- Do NOT invent material properties not supported by the RAG context.\n"
                    "- Do NOT invent local facility names, street addresses, or phone numbers.\n"
                    "- Do NOT give instructions for repairing swollen batteries, mixing hazardous chemicals, "
                    "or performing unsafe electrical repairs.\n"
                    "- If `safety_override` is True or `blocked` is True, lead with a clear Safety Warning."
                )
                payload_text = (
                    f"User Input: {user_input}\n"
                    f"Identified Object: {meta['object']} | Material: {meta['material']}\n"
                    f"Selected Tool: {selected_tool} | Safety Override: {safety_override}\n"
                    f"Selection Reason: {reason}\n\n"
                    f"Tool Result JSON:\n{json.dumps(tool_result, indent=2)}\n\n"
                    f"Retrieved RAG Context:\n{rag_payload.get('context') or 'None found.'}"
                )
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": payload_text},
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return redact_api_key(content, api_key=self.api_key)
            except Exception as exc:
                err = classify_groq_exception(exc, api_key=self.api_key, model=self.model)
                logger.warning("Groq answer synthesis failed (%s): %s", err.error_type, err)
                if api_error_holder is not None:
                    api_error_holder["error_type"] = err.error_type
                    api_error_holder["message"] = str(err)

        return self._format_deterministic_answer(
            meta=meta,
            selected_tool=selected_tool,
            reason=reason,
            rag_payload=rag_payload,
            tool_result=tool_result,
            safety_override=safety_override,
        )

    @staticmethod
    def _format_deterministic_answer(
        meta: Dict[str, str],
        selected_tool: str,
        reason: str,
        rag_payload: Dict[str, Any],
        tool_result: Dict[str, Any],
        safety_override: bool,
    ) -> str:
        """Produce a clean, grounded fallback response when Groq is offline/unset."""
        label = FUNC_TO_LABEL.get(selected_tool, selected_tool)
        lines: List[str] = []

        if safety_override or tool_result.get("blocked"):
            lines.append(f"⚠️ **Safety Priority Override ({tool_result.get('risk_level', 'High')} Risk)**")
        lines.append(f"**Item:** {meta['object']} | **Material:** {meta['material']}")
        lines.append(f"**Selected Tool:** `{selected_tool}` ({label})")
        lines.append(f"**Why:** {reason}")

        if tool_result.get("summary"):
            lines.append(f"\n**Summary:** {tool_result['summary']}")

        list_sections = [
            ("flagged_conditions", "Flagged Conditions"),
            ("hazards", "Potential Hazards"),
            ("precautions", "Safety Precautions"),
            ("repair_methods", "Repair Methods"),
            ("tools_and_materials", "Tools & Materials Needed"),
            ("alternative_uses", "Alternative Uses"),
            ("creative_ideas", "Upcycling Ideas"),
            ("required_materials", "Required Materials"),
            ("preparation_steps", "Preparation Steps"),
            ("segregation_rules", "Segregation Rules"),
            ("disposal_methods", "Disposal Methods"),
            ("authorized_facilities", "Authorized Collection Facilities (General Categories)"),
            ("steps", "Action Steps"),
            ("instructions", "Instructions"),
            ("safety_notes", "Safety Notes"),
        ]
        for key, heading in list_sections:
            items = tool_result.get(key)
            if isinstance(items, list) and items:
                lines.append(f"\n**{heading}:**")
                for item in items:
                    lines.append(f"- {item}")

        if tool_result.get("facility_disclaimer"):
            lines.append(f"\n*Note: {tool_result['facility_disclaimer']}*")

        if not rag_payload.get("found"):
            lines.append(
                "\n*Knowledge Base Note: No exact local document matched this query; "
                "advice is limited to general safety precautions without assuming unverified material properties.*"
            )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Public Entry Points: Mode A (Auto) & Mode B (Manual)
    # ------------------------------------------------------------------

    def _execute_tool_safely(
        self,
        tool_name: str,
        user_input: str,
        rag_payload: Dict[str, Any],
        api_error_holder: Dict[str, str],
    ) -> Dict[str, Any]:
        """Run a specialized tool, falling back to offline RAG mode on Groq API errors."""
        should_use_llm = (self.client is not None) and (not api_error_holder)
        try:
            return execute_tool(
                tool_name=tool_name,
                user_input=user_input,
                rag_context=rag_payload,
                api_key=self.api_key,
                model=self.model,
                use_llm=should_use_llm,
            )
        except GroqIntegrationError as err:
            api_error_holder["error_type"] = err.error_type
            api_error_holder["message"] = str(err)
            return execute_tool(
                tool_name=tool_name,
                user_input=user_input,
                rag_context=rag_payload,
                api_key=self.api_key,
                model=self.model,
                use_llm=False,
            )

    def run_automatic_mode(
        self,
        user_input: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """MODE A: Autonomous 8-step RAG + tool-calling agent workflow."""
        combined_input = self._combine_with_history(user_input, chat_history)
        has_history = bool(chat_history and any(m.get("role") == "user" for m in chat_history))

        # Step 4: Retrieve relevant RAG knowledge
        rag_payload = self.rag.retrieve_context(combined_input, top_k=3)

        # Steps 1-3: Analyse input & identify object, material, condition, goal
        meta = self._extract_item_metadata(combined_input, rag_payload)

        # Safety always takes priority
        safety_report = safety_checker(combined_input, rag_payload)

        # Clarification check for ambiguous non-emergency inputs
        clarification_q = self._needs_clarification(
            combined_input=combined_input,
            meta=meta,
            rag_payload=rag_payload,
            safety_report=safety_report,
            has_history=has_history,
        )
        if clarification_q:
            return {
                "mode": "auto",
                "object": meta["object"],
                "material": meta["material"],
                "condition": meta["condition"],
                "goal": meta["goal"],
                "selected_tool": None,
                "selected_tool_label": None,
                "reason": "Input is ambiguous; asking the user for clarification before selecting a tool.",
                "retrieved_sources": rag_payload.get("titles", []),
                "tool_result": None,
                "final_answer": clarification_q,
                "needs_clarification": True,
                "clarification_question": clarification_q,
                "safety_override": False,
                "risk_level": safety_report["risk_level"],
                "rag_found": rag_payload.get("found", False),
                "api_error": None,
            }

        # Step 5: Select an appropriate tool (Groq tool calling or fallback)
        safety_override = False
        api_error_holder: Dict[str, str] = {}
        if self.client is not None and not (
            safety_report["risk_level"] == "Critical" or safety_report["blocked_actions"]
        ):
            try:
                decision = self._select_tool_with_groq(combined_input, rag_payload, meta, safety_report)
                if decision.get("action") == "clarify":
                    q = str(decision["question"])
                    return {
                        "mode": "auto",
                        "object": meta["object"],
                        "material": meta["material"],
                        "condition": meta["condition"],
                        "goal": meta["goal"],
                        "selected_tool": None,
                        "selected_tool_label": None,
                        "reason": "Agent requested clarification due to ambiguous input.",
                        "retrieved_sources": rag_payload.get("titles", []),
                        "tool_result": None,
                        "final_answer": q,
                        "needs_clarification": True,
                        "clarification_question": q,
                        "safety_override": False,
                        "risk_level": safety_report["risk_level"],
                        "rag_found": rag_payload.get("found", False),
                        "api_error": None,
                    }
                selected_tool = str(decision["selected_tool"])
                reason = str(decision["reason"])
                if decision.get("object"):
                    meta["object"] = str(decision["object"])
                if decision.get("material"):
                    meta["material"] = str(decision["material"])
            except GroqIntegrationError as err:
                api_error_holder["error_type"] = err.error_type
                api_error_holder["message"] = str(err)
                selected_tool, reason = self._select_tool_deterministic(meta, safety_report)
        else:
            selected_tool, reason = self._select_tool_deterministic(meta, safety_report)

        # Enforce hard safety priority over any tool selection
        selected_label = FUNC_TO_LABEL[selected_tool]
        if selected_label in safety_report["blocked_actions"] or (
            safety_report["risk_level"] == "Critical" and selected_tool != "safety_checker"
        ):
            safety_override = True
            selected_tool = "safety_checker"
            selected_label = "Safety Check"
            reason = f"Safety priority override: {safety_report['summary']}"

        # Step 6: Execute the selected tool
        tool_result = self._execute_tool_safely(
            tool_name=selected_tool,
            user_input=combined_input,
            rag_payload=rag_payload,
            api_error_holder=api_error_holder,
        )

        # Step 7: Synthesize grounded explanation and action plan
        final_answer = self._synthesize_final_answer(
            user_input=combined_input,
            meta=meta,
            selected_tool=selected_tool,
            reason=reason,
            rag_payload=rag_payload,
            tool_result=tool_result,
            safety_override=safety_override,
            api_error_holder=api_error_holder,
        )

        # Step 8: Return structured results
        return {
            "mode": "auto",
            "object": meta["object"],
            "material": meta["material"],
            "condition": meta["condition"],
            "goal": meta["goal"],
            "selected_tool": selected_tool,
            "selected_tool_label": selected_label,
            "reason": reason,
            "retrieved_sources": rag_payload.get("titles", []),
            "tool_result": tool_result,
            "final_answer": final_answer,
            "needs_clarification": False,
            "clarification_question": None,
            "safety_override": safety_override,
            "risk_level": tool_result.get("risk_level", safety_report["risk_level"]),
            "rag_found": rag_payload.get("found", False),
            "api_error": api_error_holder or None,
        }

    def run_manual_mode(
        self,
        user_input: str,
        selected_tool: str,
    ) -> Dict[str, Any]:
        """MODE B: Execute the user-selected tool unless a safety restriction overrides it."""
        cleaned_input = (user_input or "").strip()
        if not cleaned_input:
            raise ValueError("User input cannot be empty in Manual Mode.")

        requested_func, requested_label = normalize_tool_name(selected_tool)
        rag_payload = self.rag.retrieve_context(cleaned_input, top_k=3)
        meta = self._extract_item_metadata(cleaned_input, rag_payload)

        # Safety checks always take priority
        safety_report = safety_checker(cleaned_input, rag_payload)

        safety_override = False
        effective_func = requested_func
        effective_label = requested_label
        api_error_holder: Dict[str, str] = {}

        if requested_label in safety_report["blocked_actions"]:
            safety_override = True
            effective_func = "safety_checker"
            effective_label = "Safety Check"
            tool_result = dict(safety_report)
            tool_result["blocked_requested_tool"] = requested_func
            reason = (
                f"Safety override: User selected '{requested_label}' (`{requested_func}`), "
                f"which was blocked for safety. {safety_report['summary']}"
            )
        else:
            tool_result = self._execute_tool_safely(
                tool_name=effective_func,
                user_input=cleaned_input,
                rag_payload=rag_payload,
                api_error_holder=api_error_holder,
            )
            if tool_result.get("blocked"):
                safety_override = True
                effective_func = "safety_checker"
                effective_label = "Safety Check"
                reason = (
                    f"Safety override: '{requested_label}' was blocked during execution. "
                    f"{tool_result.get('summary', '')}"
                )
            else:
                reason = f"Executed user-selected tool '{effective_label}' (`{effective_func}`) with RAG grounding."

        final_answer = self._synthesize_final_answer(
            user_input=cleaned_input,
            meta=meta,
            selected_tool=effective_func,
            reason=reason,
            rag_payload=rag_payload,
            tool_result=tool_result,
            safety_override=safety_override,
            api_error_holder=api_error_holder,
        )

        return {
            "mode": "manual",
            "object": meta["object"],
            "material": meta["material"],
            "condition": meta["condition"],
            "goal": meta["goal"],
            "requested_tool": requested_func,
            "selected_tool": effective_func,
            "selected_tool_label": effective_label,
            "reason": reason,
            "retrieved_sources": rag_payload.get("titles", []),
            "tool_result": tool_result,
            "final_answer": final_answer,
            "needs_clarification": False,
            "clarification_question": None,
            "safety_override": safety_override,
            "risk_level": tool_result.get("risk_level", safety_report["risk_level"]),
            "rag_found": rag_payload.get("found", False),
            "api_error": api_error_holder or None,
        }


if __name__ == "__main__":
    # Independent test runner for Mode A (Auto) and Mode B (Manual)
    agent = ReMatterAgent(api_key="")  # Deterministic offline verification

    print("=== MODE A: AUTO MODE TESTS ===")
    auto_cases = [
        ("Ambiguous input", "plastic bottle", None),
        ("Clarification follow-up", "It is intact and clean, I want creative ideas", [{"role": "user", "content": "plastic bottle"}]),
        ("Safe repair", "My wooden chair has a loose leg, how can I fix it?", None),
        ("Critical hazard", "My smartphone battery is swollen and hot, can I repair it?", None),
        ("Recycling query", "How do I recycle clean aluminum soda cans?", None),
    ]
    for label, prompt, history in auto_cases:
        res = agent.run_automatic_mode(prompt, chat_history=history)
        print(f"[{label}] tool={res['selected_tool']} | clarify={res['needs_clarification']} | override={res['safety_override']}")
        print(f"  object={res['object']}, material={res['material']}, sources={res['retrieved_sources']}")

    print("\n=== MODE B: MANUAL MODE TESTS ===")
    manual_cases = [
        ("Allowed manual tool", "empty glass jam jar", "Upcycle"),
        ("Allowed manual disposal", "greasy pizza box", "Disposal"),
        ("Safety override on swollen battery", "swollen lithium-ion phone battery", "Repair"),
        ("Safety override on broken glass", "broken glass mirror shards on the floor", "Reuse"),
        ("Safety override on aerosol can", "empty spray paint aerosol can", "Upcycle"),
    ]
    for label, prompt, chosen_tool in manual_cases:
        res = agent.run_manual_mode(prompt, selected_tool=chosen_tool)
        print(
            f"[{label}] requested={res['requested_tool']} -> selected={res['selected_tool']} "
            f"| override={res['safety_override']} | risk={res['risk_level']}"
        )
