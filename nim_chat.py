import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from comfy_api.latest import IO


_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)

PROVIDER_PRESETS = {
    "NIM": {
        "slug": "nim",
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "NVIDIA_API_KEY",
        "model": "minimaxai/minimax-m3.1-flash",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "low", "medium", "high", "max"],
        "reasoning_default": "low",
        "reasoning_wire": "reasoning_effort",
    },
    "Groq": {
        "slug": "groq",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "api_key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "none", "low", "medium", "high"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_effort",
    },
    "OpenRouter": {
        "slug": "openrouter",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "model": "google/gemini-2.5-flash",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning.effort",
        "reasoning_options": ["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_object",
    },
    "AI Studio / Gemini": {
        "slug": "gemini",
        "protocol": "gemini_native",
        "url": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
        "seed_key": "seed",
        "reasoning_id": "thinking_level",
        "reasoning_display": "thinking_level",
        "reasoning_options": ["default", "none", "minimal", "low", "medium", "high"],
        "reasoning_default": "low",
        "reasoning_wire": "gemini_thinking",
    },
    "OpenCode Go": {
        "slug": "opencode",
        "url": "https://opencode.ai/zen/go/v1/chat/completions",
        "api_key_env": "OPENCODE_API_KEY",
        "model": "glm-5",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "none", "low", "medium", "high"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_effort",
    },
    "Mistral": {
        "slug": "mistral",
        "url": "https://api.mistral.ai/v1/chat/completions",
        "api_key_env": "MISTRAL_API_KEY",
        "model": "mistral-large-latest",
        "seed_key": "random_seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "none", "low", "medium", "high"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_effort",
        "has_prompt_mode": True,
    },
    "Local": {
        "slug": "local",
        "url": "http://127.0.0.1:8080/v1/chat/completions",
        "api_key_env": "",
        "model": "local-model",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "none", "low", "medium", "high"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_effort",
        "has_base_url": True,
        "optional_api_key": True,
    },
    "Custom": {
        "slug": "custom",
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "OPENAI_API_KEY",
        "model": "",
        "seed_key": "seed",
        "reasoning_id": "reasoning_effort",
        "reasoning_display": "reasoning_effort",
        "reasoning_options": ["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
        "reasoning_default": "default",
        "reasoning_wire": "reasoning_effort",
        "has_base_url": True,
    },
}


def _normalize_chat_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith(("/v1", "/openai")):
        return f"{clean}/chat/completions"
    return clean


def _build_provider_option(name: str, cfg: dict) -> IO.DynamicCombo.Option:
    slug = cfg["slug"]
    inputs = []
    if cfg.get("has_base_url", False):
        inputs.append(IO.String.Input(f"{slug}_base_url", display_name="base_url", default=cfg["url"]))
    inputs.append(IO.String.Input(f"{slug}_model", display_name="model", default=cfg["model"]))
    inputs.append(
        IO.String.Input(
            f"{slug}_api_key_env",
            display_name="api_key_env",
            default=cfg["api_key_env"],
            optional=bool(cfg.get("optional_api_key", False)),
            advanced=bool(cfg.get("optional_api_key", False)),
        )
    )
    inputs.append(
        IO.Combo.Input(
            f"{slug}_{cfg['reasoning_id']}",
            options=cfg["reasoning_options"],
            default=cfg["reasoning_default"],
            display_name=cfg["reasoning_display"],
        )
    )
    if cfg.get("has_prompt_mode", False):
        inputs.append(
            IO.Combo.Input(
                f"{slug}_prompt_mode",
                options=["default", "reasoning"],
                default="default",
                display_name="prompt_mode",
            )
        )
    return IO.DynamicCombo.Option(name, inputs)


def _extract_content_and_reasoning(msg: dict) -> tuple[str, str]:
    reasoning_parts = []
    raw_rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(raw_rc, str) and raw_rc.strip():
        reasoning_parts.append(raw_rc.strip())

    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        text_parts = []
        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "thinking":
                thinking_items = block.get("thinking")
                if isinstance(thinking_items, list):
                    for item in thinking_items:
                        if isinstance(item, dict) and item.get("text"):
                            reasoning_parts.append(str(item["text"]).strip())
                        elif isinstance(item, str) and item.strip():
                            reasoning_parts.append(item.strip())
                elif isinstance(block.get("text"), str) and block["text"].strip():
                    reasoning_parts.append(block["text"].strip())
            elif btype == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        content = "\n".join(text_parts).strip()
    else:
        content = (raw_content or "").strip()

    if "<think>" in content:
        think_parts = [m.strip() for m in _THINK_RE.findall(content) if m.strip()]
        if not reasoning_parts and think_parts:
            reasoning_parts.extend(think_parts)
        content = _THINK_RE.sub("", content).strip()

    return content, "\n".join(reasoning_parts).strip()


def _build_gemini_request(
    url_template: str,
    model: str,
    api_key: str,
    prompt: str,
    system_prompt: str,
    thinking_level: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> urllib.request.Request:
    model_id = model.strip()
    if model_id.startswith("models/"):
        model_id = model_id[len("models/"):]
    url = url_template.format(model=urllib.parse.quote(model_id, safe=".-_"))

    gen_cfg = {
        "temperature": temperature,
        "topP": top_p,
        "maxOutputTokens": max_tokens,
        "seed": int(seed) & 0x7FFFFFFF,
    }
    if thinking_level == "none":
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
    elif thinking_level and thinking_level != "default":
        gen_cfg["thinkingConfig"] = {
            "thinkingLevel": thinking_level.upper(),
            "includeThoughts": True,
        }

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}

    return urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-goog-api-key": api_key,
        },
        method="POST",
    )


def _extract_gemini_content_and_reasoning(data: dict, model: str) -> tuple[str, str]:
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback")
        raise RuntimeError(f"Gemini '{model}' returned no candidates (promptFeedback={feedback}).")

    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text_parts = []
    reasoning_parts = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        txt = part.get("text")
        if not isinstance(txt, str) or not txt:
            continue
        if part.get("thought"):
            reasoning_parts.append(txt.strip())
        else:
            text_parts.append(txt)

    content = "".join(text_parts).strip()
    if "<think>" in content:
        think_parts = [m.strip() for m in _THINK_RE.findall(content) if m.strip()]
        if not reasoning_parts and think_parts:
            reasoning_parts.extend(think_parts)
        content = _THINK_RE.sub("", content).strip()

    if not content:
        raise RuntimeError(
            f"Model '{model}' returned empty content (finishReason={cand.get('finishReason')}). "
            "Try increasing max_tokens."
        )
    return content, "\n".join(reasoning_parts).strip()


class OpenAICompatChat(IO.ComfyNode):
    """Multi-provider OpenAI-compatible chat node with per-provider endpoints and native reasoning controls."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenAICompatChat",
            display_name="OpenAI-Compat Chat (Multi-Provider)",
            category="AutoRound/Prompt",
            description=(
                "Multi-provider OpenAI-compatible chat node (NIM, Groq, OpenRouter, "
                "AI Studio / Gemini, OpenCode Go, Mistral, Local, Custom) using env-var API keys."
            ),
            inputs=[
                IO.String.Input("prompt", multiline=True, default=""),
                IO.String.Input("system_prompt", multiline=True, default=""),
                IO.DynamicCombo.Input(
                    "provider",
                    options=[_build_provider_option(name, cfg) for name, cfg in PROVIDER_PRESETS.items()],
                ),
                IO.Float.Input("temperature", default=1.0, min=0.0, max=2.0, step=0.05),
                IO.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.05),
                IO.Int.Input("max_tokens", default=2048, min=64, max=16384, step=64),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                ),
            ],
            outputs=[
                IO.String.Output(display_name="text"),
                IO.String.Output(display_name="reasoning"),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        system_prompt: str,
        provider: dict,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int,
    ) -> IO.NodeOutput:
        provider_name = provider.get("provider", "NIM")
        preset = PROVIDER_PRESETS.get(provider_name, PROVIDER_PRESETS["Custom"])
        slug = preset["slug"]

        def _pget(field: str, default=""):
            skey = f"{slug}_{field}"
            return provider[skey] if skey in provider else provider.get(field, default)

        if preset.get("has_base_url", False):
            url = _normalize_chat_url(_pget("base_url") or preset["url"])
        else:
            url = preset["url"]

        model = (_pget("model") or "").strip()
        env_name = (_pget("api_key_env") or "").strip()
        if not env_name and not preset.get("optional_api_key", False) and not preset.get("has_base_url", False):
            env_name = preset["api_key_env"]
        api_key = os.environ.get(env_name, "").strip() if env_name else ""

        is_local = (provider_name == "Local") or any(h in url for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        if not api_key and not is_local:
            raise RuntimeError(
                f"Environment variable '{env_name or preset['api_key_env']}' is not set. "
                f"Export it before starting ComfyUI (e.g. set -gx {env_name or preset['api_key_env']} ...)."
            )

        reasoning_val = _pget(preset["reasoning_id"], "default")
        if preset.get("protocol") == "gemini_native":
            req = _build_gemini_request(
                url,
                model,
                api_key,
                prompt,
                system_prompt,
                reasoning_val,
                temperature,
                top_p,
                max_tokens,
                seed,
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"API HTTP {e.code} ({provider_name} / {model}): {body}") from e
            content, reasoning = _extract_gemini_content_and_reasoning(data, model)
            return IO.NodeOutput(content, reasoning)

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if preset.get("seed_key"):
            payload[preset["seed_key"]] = int(seed) & 0x7FFFFFFF

        if reasoning_val and reasoning_val != "default":
            if preset["reasoning_wire"] == "reasoning_object":
                payload["reasoning"] = {"effort": reasoning_val}
            else:
                payload["reasoning_effort"] = reasoning_val

        prompt_mode = _pget("prompt_mode", "default")
        if preset.get("has_prompt_mode", False) and prompt_mode == "reasoning":
            payload["prompt_mode"] = "reasoning"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API HTTP {e.code} ({provider_name} / {model}): {body}") from e

        msg = data["choices"][0]["message"]
        content, reasoning = _extract_content_and_reasoning(msg)

        if not content:
            raise RuntimeError(
                f"Model '{model}' returned empty content (finish_reason="
                f"{data['choices'][0].get('finish_reason')}). Try increasing max_tokens."
            )

        return IO.NodeOutput(content, reasoning)


NODE_CLASS_MAPPINGS = {
    "OpenAICompatChat": OpenAICompatChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenAICompatChat": "OpenAI-Compat Chat (Multi-Provider)",
}
