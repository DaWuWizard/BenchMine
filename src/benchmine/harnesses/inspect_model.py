"""Use Inspect's existing solvers and scoring with an isolated text CLI."""

from __future__ import annotations

import asyncio
from threading import Event

from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelAPI, ModelOutput, ModelUsage, modelapi
from inspect_ai.tool import ToolChoice, ToolInfo

from benchmine.harnesses import Target
from benchmine.harnesses.process import CancelSignal, Cancellation, HarnessError


@modelapi(name="benchmine-harness")
class HarnessModel(ModelAPI):
    # ModelAPI's registry records constructor arguments in eval logs. Runtime
    # state is attached separately so no process or auth configuration enters it.
    target: Target
    category_cancel: CancelSignal

    async def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig,
    ) -> ModelOutput:
        if tools or not input or input[-1].role != "user" or any(
            message.role != "system" for message in input[:-1]
        ) or any(not isinstance(message.content, str) for message in input):
            raise HarnessError("harness-requires-single-turn-text-without-tools")

        if self.category_cancel.is_set():
            raise HarnessError("harness-cancelled")
        call_cancel = Event()
        task = asyncio.create_task(asyncio.to_thread(
            self.target.adapter.complete, self.target.identity, input[-1].text,
            "\n\n".join(message.text for message in input[:-1]),
            timeout=float(config.timeout or 240), cancel=Cancellation(call_cancel, self.category_cancel),
        ))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            call_cancel.set()
            await asyncio.gather(task, return_exceptions=True)
            raise
        output = ModelOutput.from_content(self.target.identity.model_id, result.content)
        output.time = result.elapsed_sec
        if result.prompt_tokens or result.completion_tokens:
            output.usage = ModelUsage(
                input_tokens=result.prompt_tokens,
                output_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            )
        return output


def inspect_model(target: Target, config: GenerateConfig, cancel: CancelSignal) -> Model:
    api = HarnessModel(model_name=target.alias)
    api.target = target
    api.category_cancel = cancel
    return Model(api, config)
