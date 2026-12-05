"""Pinned, free-only Tinker text rendering, training, and checkpoint validation."""

from __future__ import annotations

import base64
import json
from importlib.metadata import version

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ORIGIN = "https://tinker.thinkingmachines.dev"
API = ORIGIN + "/services/tinker-prod"
RANK = 8
LR = 1.5e-4


class FreeTierStop(RuntimeError):
    pass


class Native:
    def __init__(self, emit):
        import httpx
        import tinker
        from tinker.lib import internal_client_holder as holder
        from tml_renderers import chat, renderers
        from tml_renderers import tinker as rendering

        if version("tinker") != "0.41.0" or version("tml-renderers") != "0.5.0":
            raise ValueError("install the pinned SDK and renderer versions")
        self.tinker, self.chat, self.rendering = tinker, chat, rendering
        self.renderers = {effort: renderers.Inkling2(effort=effort) for effort in (0.0, 0.2, 0.7)}
        self.emit = emit
        self.stop_reason = None
        original = holder.AsyncTinker

        async def request_guard(request):
            self.check()
            if request.url.scheme != "https" or request.url.host != "tinker.thinkingmachines.dev":
                raise RuntimeError("unexpected Tinker destination")

        async def response_guard(response):
            if response.status_code in (402, 429):
                self.stop_reason = f"HTTP {response.status_code} at {response.request.url.path}"
                self.emit("free_tier_stop", reason=self.stop_reason,
                          request_id=response.headers.get("x-request-id"),
                          retry_after=response.headers.get("retry-after"))
                self.check()

        # The pinned SDK retries some failures inside its sampler and futures.
        # Apply the stop at the HTTP layer before any SDK retry can go out.
        def guarded_client(**kwargs):
            kwargs["max_retries"] = 0
            kwargs["http_client"] = httpx.AsyncClient(
                follow_redirects=False, timeout=45,
                event_hooks={"request": [request_guard], "response": [response_guard]},
            )
            return original(**kwargs)

        holder.AsyncTinker = guarded_client
        self.restore_transport = lambda: setattr(holder, "AsyncTinker", original)
        try:
            self.service = tinker.ServiceClient(base_url=API, display_name="SLT-BPD-03")
            self.rest = tinker.RestClient(base_url=API)
            available = self.result(self.rest.get_server_capabilities()).supported_models
            match = [m for m in available if m.model_name == MODEL and m.trainable and m.sampleable]
            if len(match) != 1:
                raise FreeTierStop("exact free model lacks trainable/sampleable capability")
            self.emit("capabilities", model=match[0].model_dump())
        except BaseException:
            self.restore_transport()
            raise

    def check(self):
        if self.stop_reason:
            raise FreeTierStop(self.stop_reason)

    def result(self, future):
        try:
            return future.result(timeout=180)
        finally:
            self.check()

    def message(self, role, text):
        return self.chat.OpenAIMessage.from_openai_chat_dict({"role": role, "content": text})

    def prompt(self, text, effort):
        renderer = self.renderers[effort]
        spans, parser = renderer.render_for_completion([self.message("user", text)])
        return self.rendering.token_spans_to_tinker_model_input(spans), parser

    def train_client(self, seed, state=None):
        if state is None:
            client = self.result(self.service.create_lora_training_client(
                base_model=MODEL, rank=RANK, seed=seed,
            ))
        else:
            self.check_weights(state)
            client = self.result(self.service.create_training_client_from_state_with_optimizer(state))
        info = client.get_info().model_dump()
        if (info["model_data"]["model_name"], info["is_lora"], info["lora_rank"]) != (MODEL, True, RANK):
            raise FreeTierStop("training client reports an unexpected base model or LoRA rank")
        self.emit("training_client", seed=seed, parent_state=state, info=info)
        return client

    def check_weights(self, path):
        if not path.startswith("tinker://"):
            raise ValueError("expected a Tinker checkpoint path")
        info = self.result(self.rest.get_weights_info_by_tinker_path(path))
        if (info.base_model, info.is_lora, info.lora_rank) != (MODEL, True, RANK):
            raise FreeTierStop("checkpoint has unexpected base, adapter type, or rank")
        return info.model_dump()

    def sampler(self, path=None):
        if path is None:
            future = self.service.create_sampling_client(base_model=MODEL)
        else:
            self.check_weights(path)
            future = self.service.create_sampling_client(model_path=path)
        client = self.result(future)
        handle = json.loads(base64.urlsafe_b64decode(client.get_sampler_handle()))
        info = self.result(self.rest.get_sampler(handle["sampling_session_id"]))
        if (info.base_model, info.model_path) != (MODEL, path):
            raise FreeTierStop("sampler reports a different base model or checkpoint")
        self.emit("sampler", **info.model_dump())
        return client

    def sample(self, sampler, text, effort, cap, seed):
        model_input, _ = self.prompt(text, effort)
        if model_input.length + cap > 65_536:
            raise ValueError("Tinker context exceeds the model contract")
        self.check()
        response = self.result(sampler.sample(
            prompt=model_input, num_samples=1,
            sampling_params=self.tinker.SamplingParams(
                max_tokens=cap, temperature=0, seed=seed, stop=self.renderers[effort].stop(),
            ),
        )).sequences[0]
        tokens = list(response.tokens)
        rendered_text = self.renderers[effort].tokenizer.decode(tokens)
        content = rendered_text.rsplit("<|content_text|>", 1)
        answer = content[-1].split("<|end_message|>", 1)[0] if len(content) == 2 else ""
        return {"text": answer.strip(), "prompt_tokens": model_input.length,
                "completion_tokens": len(tokens), "stop_reason": str(response.stop_reason)}

    def rendered_sft(self, prompt, response, effort=0.2):
        renderer = self.renderers[effort]
        (example,) = renderer.render_for_sft([self.message("user", prompt),
                                              self.message("assistant", response)])
        model_input, weights = self.rendering.training_example_to_tinker_model_input_and_weights(example)
        return model_input.to_ints(), weights

    def datum(self, tokens, unshifted_weights):
        types = self.tinker.types
        if len(tokens) != len(unshifted_weights) or len(tokens) > 65_536:
            raise ValueError("invalid token and loss lengths")
        return types.Datum(
            model_input=types.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[len(tokens) - 1]),
                "weights": types.TensorData(data=unshifted_weights[1:], dtype="float32", shape=[len(tokens) - 1]),
            },
        )

    def update(self, client, data):
        self.check()
        fb = self.result(client.forward_backward(data, "cross_entropy"))
        opt = self.result(client.optim_step(self.tinker.AdamParams(learning_rate=LR)))
        return {"forward_backward": dict(fb.metrics), "optim_step": opt.model_dump()}

    def save_sampler(self, client, name):
        self.check()
        ttl = 14 * 86400
        sampler = self.result(client.save_weights_for_sampler(name + "-sampler", ttl_seconds=ttl))
        self.emit("checkpoint", name=name, sampler=sampler.path, ttl_seconds=ttl)
        return sampler.path

    def save(self, client, name):
        sampler = self.save_sampler(client, name)
        ttl = 14 * 86400
        state = self.result(client.save_state(name, ttl_seconds=ttl))
        self.emit("training_state", name=name, state=state.path, ttl_seconds=ttl)
        return state.path, sampler

    def recycle_training_session(self):
        self.result(self.service.close("success", detail="finished admitted training wave"))
        self.service = self.tinker.ServiceClient(base_url=API, display_name="SLT-BPD-03")
        self.emit("training_wave_released")

    def close(self, status="success"):
        try:
            if not self.stop_reason:
                self.result(self.service.close(status))
        finally:
            self.restore_transport()
