"""Opt-in against a local server with a completed image LoRA run. No generation."""

import asyncio
import os
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.skipif(
    os.getenv("FIZGIG_LIVE") != "1", reason="requires a running Fizgig instance"
)
def test_live_read_only(tmp_path):
    async def run():
        params = StdioServerParameters(
            command="fizgig-mcp",
            env={**os.environ, "FIZGIG_ENABLE": "", "FIZGIG_STATE": str(tmp_path)},
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            await s.initialize()

            async def call(tool, **args):
                r = await s.call_tool(tool, args)
                assert not r.isError, tool
                return r.structuredContent

            assert (await call("inspect_studio"))["enabled"] == []
            current = await call("get_profile")
            for run in (await call("list_runs"))["runs"]:
                items = (await call("list_checkpoints", run=run["run"], limit=50))[
                    "items"
                ]
                items.sort(
                    key=lambda item: (
                        not current["report_name"].startswith(
                            Path(item["name"]).stem + "_"
                        )
                    )
                )
                for item in items[:1]:
                    if item["kind"] != "lora":
                        continue
                    ck = item["checkpoint"]
                    info = await call("inspect_lora", checkpoint=ck)
                    if not (info["can_compare"] and info["can_profile"]):
                        continue
                    plan = await call("profile_lora", checkpoint=ck)
                    measured = await call(
                        "profile_lora",
                        checkpoint=ck,
                        mode="quick",
                        prompt="trigger, a person",
                        class_prompt="a person",
                    )
                    assert (
                        not measured["enabled"]
                        and "inference_int8" in measured["model_choices"]
                    )
                    assert "model_choices" not in plan
                    if plan["report_name"] == current["report_name"]:
                        assert plan["collision"]
                        groups = (await call("get_profile", checkpoint=ck))["profile"][
                            "groups"
                        ]
                    else:
                        groups = []
                    if groups:
                        analysis = await call("analyze_profile", checkpoint=ck)
                        assert len(analysis["groups"]) == len(groups)
                        rec = await call("recommend_adjustments", checkpoint=ck)
                        if rec["variants"]:
                            sweep = await call(
                                "sweep_blocks",
                                checkpoint=ck,
                                trigger_prompt="trigger, a person",
                                class_prompt="a person",
                                seeds=[2718, 3141],
                                variants=rec["variants"],
                                use_gallery=analysis["gallery_selection_count"] == 3,
                            )
                            assert not sweep["enabled"] and sweep["renders"] == 24
                    ids = (
                        groups[0]["blocks"]
                        if groups
                        else [info["layout"]["groups"][0]["blocks"][0]["id"]]
                    )
                    preview = await call(
                        "compare_blocks",
                        checkpoint=ck,
                        prompts=["trigger jacket", "jacket"],
                        seeds=[2718, 3141],
                        overrides={i: 0.8 for i in ids},
                    )
                    assert preview["renders"] == 8 and not preview["enabled"]
                    assert preview["model_choices"] == measured["model_choices"]
                    assert preview["render_settings"] == measured["render_settings"]
                    return
            pytest.fail("No supported still-image run available")

    asyncio.run(run())
