import asyncio
import base64
import inspect
import json
import logging
from dataclasses import dataclass

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ConfigDict, ValidationError, create_model

from .client import Client, Problem
from .config import package_version
from .runner import Workbench
from .store import Store


@dataclass(frozen=True)
class Kind:
    """What a tool may change, and so the hints a client gets. Hints never replace FIZGIG_ENABLE."""

    name: str
    read_only: bool
    destructive: bool = False
    idempotent: bool | None = None  # MCP gives it a meaning only for tools that write

    def annotations(self) -> types.ToolAnnotations:
        return types.ToolAnnotations(
            readOnlyHint=self.read_only,
            destructiveHint=self.destructive,
            idempotentHint=self.idempotent,
            openWorldHint=False,
        )


# READ and PREVIEW change nothing of the user's. They do keep local bookkeeping in FIZGIG_STATE:
# the handles a reply names and, for a preview, the plan that run_experiment needs.
READ = Kind("read", read_only=True)
PREVIEW = Kind("preview", read_only=True)
# Can replace a saved set of reviews. A repeated save is refused, because the revision moved on.
REVIEW = Kind("review", read_only=False, destructive=True, idempotent=True)
# Each follow-up replaces the latest decision, which makes an earlier confirmation preview unusable.
DECIDE = Kind("decide", read_only=False, destructive=True, idempotent=False)
# Starts work and can replace settings or captions, or end a training run. A plan_id is submitted at most once.
RUN = Kind("run", read_only=False, destructive=True, idempotent=True)
# Each call can start the next training of an approved search.
ADVANCE = Kind("advance", read_only=False, destructive=True, idempotent=False)
# Only keeps a search from starting more. Repeating it changes nothing.
CANCEL = Kind("cancel", read_only=False, destructive=False, idempotent=True)

# Every tool, in the order clients see, with what it may change. There is no default: a new tool
# needs a kind here, and tests/tool_guard.py fails a tool that does more than its kind allows.
TOOLS = {
    "list_evaluation_suites": READ,
    "plan_evaluation": PREVIEW,
    "plan_finalists": PREVIEW,
    "training_baseline": READ,
    "review_sample_prompts": READ,
    "inspect_royale": READ,
    "scan_epochs": READ,
    "compare_epochs": PREVIEW,
    "get_epoch_results": REVIEW,
    "list_runs": READ,
    "list_checkpoints": READ,
    "inspect_lora": READ,
    "inspect_studio": READ,
    "profile_lora": PREVIEW,
    "get_profile": READ,
    "compare_blocks": PREVIEW,
    "run_experiment": RUN,
    "get_experiment": READ,
    "list_experiments": READ,
    "get_comparison": READ,
    "analyze_profile": READ,
    "validate_profile": READ,
    "recommend_adjustments": READ,
    "compare_profiles": READ,
    "sweep_blocks": PREVIEW,
    "score_experiment": REVIEW,
    "comparison_grid": READ,
    "rank_variants": DECIDE,
    "save_studio_setup": PREVIEW,
    "replay_studio_setup": PREVIEW,
    "plan_training_settings": PREVIEW,
    "plan_trigger_test": PREVIEW,
    "get_training_status": READ,
    "get_training_signals": READ,
    "inspect_dataset": READ,
    "plan_masks": PREVIEW,
    "plan_image_prep": PREVIEW,
    "plan_dataset_screen": PREVIEW,
    "plan_caption_edit": PREVIEW,
    "plan_picture_removal": PREVIEW,
    "plan_picture_restore": PREVIEW,
    "plan_recaption": PREVIEW,
    "plan_caption_restore": PREVIEW,
    "score_two_subjects": READ,
    "get_mask_info": READ,
    "check_trigger_tokens": READ,
    "list_render_profiles": READ,
    "plan_full_quality_test": PREVIEW,
    "get_full_quality_renders": READ,
    "plan_comfy_loras": PREVIEW,
    "compare_runs": READ,
    "review_dataset": READ,
    "get_stopping_advice": READ,
    "plan_new_training": PREVIEW,
    "plan_training_start": PREVIEW,
    "plan_training_pause": PREVIEW,
    "plan_training_resume": PREVIEW,
    "plan_training_stop": PREVIEW,
    "plan_hyperparameter_search": PREVIEW,
    "continue_search": ADVANCE,
    "cancel_search": CANCEL,
    "get_search": READ,
}

WRITES = frozenset(name for name, kind in TOOLS.items() if not kind.read_only)


def build(workbench):
    server = Server("fizgig-mcp", version=package_version())
    models = {}
    tools = []
    for name, kind in TOOLS.items():
        fn = getattr(workbench, name)
        fields = {
            p.name: (
                p.annotation,
                ... if p.default == inspect.Parameter.empty else p.default,
            )
            for p in inspect.signature(fn).parameters.values()
        }
        model = create_model(
            name, __config__=ConfigDict(extra="forbid", strict=True), **fields
        )
        models[name] = model
        tools.append(
            types.Tool(
                name=name,
                description=fn.__doc__,
                inputSchema=model.model_json_schema(),
                annotations=kind.annotations(),
            )
        )

    @server.list_tools()
    async def listing():
        return tools

    @server.call_tool(validate_input=False)
    async def call(name, arguments):
        try:
            if name not in models:
                raise Problem("Unknown tool. Read the tool list again.")
            args = models[name].model_validate(arguments)
            result = await asyncio.to_thread(
                getattr(workbench, name), **args.model_dump()
            )
            data, images = result if isinstance(result, tuple) else (result, [])
            content = [
                types.TextContent(
                    type="text",
                    text=json.dumps(data, ensure_ascii=False, allow_nan=False),
                )
            ]
            if name in ("comparison_grid", "get_epoch_results", "inspect_royale"):
                labels = ("Comparison grid",)
            elif name == "get_full_quality_renders":
                labels = data.get("image_labels", ())
            else:
                labels = ("Baseline", "Tweaked")
            for label, image in zip(labels, images, strict=False):
                content.extend(
                    [
                        types.TextContent(type="text", text=label),
                        types.ImageContent(
                            type="image",
                            mimeType="image/png",
                            data=base64.b64encode(image).decode(),
                        ),
                    ]
                )
            return content, data
        except Problem as e:
            message = str(e)
        except ValidationError as e:
            message = (
                "Invalid tool arguments. " + e.errors(include_input=False)[0]["msg"]
            )
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Tool %s failed (%s)",
                name,
                type(exc).__name__,
            )
            message = "Unexpected Fizgig response or local file error. Check the instance and configuration."
        return types.CallToolResult(
            isError=True, content=[types.TextContent(type="text", text=message)]
        )

    return server


async def serve():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = Client()
    app = build(Workbench(client, Store(client.url)))
    async with stdio_server() as (reader, writer):
        await app.run(reader, writer, app.create_initialization_options())


def main():
    """Serve stdio with the settings already in the environment (see cli.py)."""
    try:
        asyncio.run(serve())
    except Problem as exc:
        raise SystemExit(str(exc)) from None
