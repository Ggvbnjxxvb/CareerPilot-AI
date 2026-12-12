"""Safe Google Gemini client wrapper with explicit tool-calling loop and structured output."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from core.config import (
    DEFAULT_GEMINI_MODEL,
    FALLBACK_GEMINI_MODELS,
    GeminiAPIError,
    MissingAPIKeyError,
    get_gemini_api_key,
    get_gemini_model,
)
from core.models import ToolCallLog
from tools.registry import execute_tool_safely, get_gemini_tool_declarations

T = TypeVar("T", bound=BaseModel)


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _translate_gemini_exception(exc: Exception) -> GeminiAPIError:
    """Convert raw SDK / network exceptions into clear user-facing errors."""
    msg = str(exc)
    lower = msg.lower()
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api key" in lower or "permission" in lower:
            return GeminiAPIError(
                "Gemini API authentication failed. Please verify your GEMINI_API_KEY is valid and active."
            )
        if code == 429 or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
            return GeminiAPIError(
                "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
            )
        if code in (500, 502, 503, 504):
            return GeminiAPIError(
                "Gemini API is temporarily unavailable. Please retry in a few seconds."
            )
        return GeminiAPIError(f"Gemini API error (status {code}): {msg}")

    if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or any(
        token in lower for token in ("timed out", "timeout", "connection", "network", "dns")
    ):
        return GeminiAPIError(
            "Network error while contacting Gemini API. Check your internet connection and retry."
        )

    return GeminiAPIError(f"Unexpected Gemini error: {msg}")


class GeminiAgentClient:
    """Executes Gemini model turns with allowlisted Python tool calling and Pydantic parsing."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name or get_gemini_model() or DEFAULT_GEMINI_MODEL
        if client is not None:
            self._client = client
            self.api_key = api_key or "injected-test-client"
        else:
            resolved_key = get_gemini_api_key(session_override=api_key)
            if not resolved_key:
                raise MissingAPIKeyError(
                    "Gemini API key not configured. Add GEMINI_API_KEY to .env, "
                    ".streamlit/secrets.toml, or your environment variables."
                )
            self.api_key = resolved_key
            self._client = genai.Client(api_key=resolved_key)

    def _is_model_not_found(self, exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        msg = str(exc).lower()
        return code == 404 or "not_found" in msg or "no longer available" in msg

    def _discover_available_flash_models(self) -> List[str]:
        discovered: List[str] = []
        try:
            for model_obj in self._client.models.list():
                name = getattr(model_obj, "name", "") or ""
                short_name = name.replace("models/", "").strip()
                actions = getattr(model_obj, "supported_actions", None) or []
                supports_gen = not actions or "generateContent" in actions
                if (
                    supports_gen
                    and "gemini" in short_name.lower()
                    and "flash" in short_name.lower()
                    and "embedding" not in short_name.lower()
                ):
                    discovered.append(short_name)
        except Exception:
            pass
        return discovered

    def _call_model(
        self,
        contents: List[Any],
        config: types.GenerateContentConfig,
    ) -> Any:
        tried: List[str] = []
        candidates = [self.model_name] + [
            m for m in FALLBACK_GEMINI_MODELS if m != self.model_name
        ]
        last_exc: Optional[Exception] = None

        for candidate in candidates:
            tried.append(candidate)
            try:
                resp = self._client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=config,
                )
                self.model_name = candidate
                return resp
            except GeminiAPIError:
                raise
            except Exception as exc:
                if self._is_model_not_found(exc):
                    last_exc = exc
                    continue
                raise _translate_gemini_exception(exc) from exc

        # Last-resort dynamic model discovery if static fallbacks returned 404.
        for candidate in self._discover_available_flash_models():
            if candidate in tried:
                continue
            tried.append(candidate)
            try:
                resp = self._client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=config,
                )
                self.model_name = candidate
                return resp
            except Exception as exc:
                if self._is_model_not_found(exc):
                    last_exc = exc
                    continue
                raise _translate_gemini_exception(exc) from exc

        if last_exc is not None:
            raise _translate_gemini_exception(last_exc) from last_exc
        raise GeminiAPIError("No compatible Gemini model could be reached.")

    def _parse_schema(self, raw_text: str, schema: Type[T]) -> Optional[T]:
        cleaned = _strip_json_fences(raw_text)
        if not cleaned:
            return None
        try:
            return schema.model_validate_json(cleaned)
        except Exception:
            try:
                data = json.loads(cleaned)
                return schema.model_validate(data)
            except Exception:
                return None

    def run_agent(
        self,
        agent_name: str,
        system_instruction: str,
        user_prompt: str,
        allowed_tools: Optional[List[str]] = None,
        response_schema: Optional[Type[T]] = None,
        require_first_tool_call: bool = False,
        max_tool_rounds: int = 4,
        temperature: float = 0.3,
    ) -> Tuple[Any, List[ToolCallLog]]:
        """Run a Gemini agent turn with explicit tool execution and optional structured output."""
        tools_to_use = allowed_tools or []
        tool_logs: List[ToolCallLog] = []
        contents: List[Any] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_prompt)],
            )
        ]

        # Fast single-call structured path when no tools are needed.
        if not tools_to_use:
            cfg_kwargs: Dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": temperature,
            }
            if response_schema is not None:
                cfg_kwargs["response_mime_type"] = "application/json"
                cfg_kwargs["response_schema"] = response_schema
            response = self._call_model(contents, types.GenerateContentConfig(**cfg_kwargs))
            raw_text = getattr(response, "text", "") or ""
            if response_schema is not None:
                parsed = self._parse_schema(raw_text, response_schema)
                if parsed is None:
                    raise GeminiAPIError(
                        f"{agent_name} returned an invalid structured response. Please retry."
                    )
                return parsed, tool_logs
            if not raw_text.strip():
                raise GeminiAPIError(f"{agent_name} returned an empty response from Gemini.")
            return raw_text.strip(), tool_logs

        tool_declarations = get_gemini_tool_declarations(tools_to_use)
        last_text = ""

        for round_idx in range(max_tool_rounds):
            mode = (
                types.FunctionCallingConfigMode.ANY
                if (round_idx == 0 and require_first_tool_call)
                else types.FunctionCallingConfigMode.AUTO
            )
            tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode)
            )
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=tool_declarations,
                tool_config=tool_config,
                temperature=temperature,
            )
            response = self._call_model(contents, config)
            function_calls = getattr(response, "function_calls", None) or []

            if function_calls:
                candidates = getattr(response, "candidates", None) or []
                if candidates and getattr(candidates[0], "content", None) is not None:
                    contents.append(candidates[0].content)
                else:
                    fc_parts = [
                        types.Part.from_function_call(
                            name=fc.name,
                            args=dict(fc.args or {}),
                        )
                        for fc in function_calls
                    ]
                    contents.append(types.Content(role="model", parts=fc_parts))

                response_parts = []
                for fc in function_calls:
                    args_dict = dict(fc.args or {})
                    result_dict, status = execute_tool_safely(fc.name, args_dict)
                    tool_logs.append(
                        ToolCallLog(
                            agent=agent_name,
                            tool_name=fc.name,
                            arguments=args_dict,
                            result=result_dict,
                            status=status,  # type: ignore[arg-type]
                            timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                        )
                    )
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response=result_dict,
                        )
                    )

                contents.append(types.Content(role="user", parts=response_parts))
                continue

            last_text = getattr(response, "text", "") or ""
            if response_schema is None:
                if not last_text.strip():
                    raise GeminiAPIError(f"{agent_name} returned an empty response from Gemini.")
                return last_text.strip(), tool_logs

            parsed = self._parse_schema(last_text, response_schema)
            if parsed is not None:
                return parsed, tool_logs
            break

        # Finalize into strict structured JSON using accumulated tool context.
        if response_schema is not None:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Based on the tool results above, return ONLY the final valid JSON "
                                "matching the required schema."
                            )
                        )
                    ],
                )
            )
            final_config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=min(temperature, 0.2),
                response_mime_type="application/json",
                response_schema=response_schema,
            )
            final_resp = self._call_model(contents, final_config)
            final_text = getattr(final_resp, "text", "") or ""
            parsed_final = self._parse_schema(final_text, response_schema)
            if parsed_final is None:
                raise GeminiAPIError(
                    f"{agent_name} could not format a valid structured response. Please retry."
                )
            return parsed_final, tool_logs

        if not last_text.strip():
            raise GeminiAPIError(f"{agent_name} completed tool calls without a final summary.")
        return last_text.strip(), tool_logs
