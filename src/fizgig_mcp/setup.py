from .studio import render_body


def setup_body(name, path, plan, case, overrides):
    state = render_body(
        {**plan, "overrides": overrides},
        {"prompt": case["prompt"], "seed": case["seed"]},
    )["state"]
    values = dict(
        primary=str(path),
        donor="",
        primary_scale="1",
        donor_scale="0",
        prompt=case["prompt"],
        seed=str(case["seed"]),
        width=str(plan["width"]),
        height=str(plan["height"]),
        negative="",
        turbo=False,
        ref_path="",
        ref_mp="1.0",
        ref_strength="1",
        dit_choice="distilled",
        metrics_ref="",
        pb_on=False,
        src_on=False,
        sound_on=False,
    )
    return dict(
        name=name,
        overwrite=False,
        data=dict(
            fizgig_repair_setup=1,
            family=plan["family"],
            blocks=state["blocks"],
            values={f"repair_{k}_var": v for k, v in values.items()},
            web=dict(kf={}, region=None, mix=None, dmix=None),
        ),
    )
