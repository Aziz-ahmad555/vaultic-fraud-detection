"""Sprint 5 (D260, D262): EXP-106-tf arms and the pre-registered generalisation rule."""

from __future__ import annotations

import yaml

from vaultic.paths import CONFIG_DIR
from vaultic.sprint5 import features as f5
from vaultic.sprint5 import run as r5


def _cfg():
    return yaml.safe_load((CONFIG_DIR / "EXP-106-tf-final.yaml").read_text("utf-8"))


def test_arms_cover_every_built_kind_once():
    arms = r5.arms(_cfg())
    names = [a["name"] for a in arms]
    assert len(names) == len(set(names)) == 3 + 1 + 6 + 6 + 1
    kinds = {a["kind"] for a in arms if a["kind"]}
    assert kinds == set(f5.kinds())  # every feature file is used, none is missing
    # no re-tuning for sweep, entity-set and sensitivity arms (D256 / D262)
    for a in arms:
        if a["name"] != "T5":
            assert a["config"] == f"EXP-106-tf-{a['name'][0]}-tuned"
    assert {a["name"]: a["drop"] for a in arms}["C_nohub"] == ["g_shared_nonhub"]


def _fam(ab, ab_p, bc):
    return {"A-B": {"diff": ab, "p_holm": ab_p}, "B-C": {"diff": bc, "p_holm": 0.5},
            "A-C": {"diff": ab + bc, "p_holm": 0.01}}  # fmt: skip


def test_generalisation_rule():
    assert r5.generalisation_rule(_fam(0.30, 0.001, 0.01))["generalises"]
    assert not r5.generalisation_rule(_fam(0.30, 0.08, 0.01))["generalises"]  # not significant
    assert not r5.generalisation_rule(_fam(-0.02, 0.001, 0.01))["generalises"]  # wrong sign
    assert not r5.generalisation_rule(_fam(0.01, 0.001, 0.05))["generalises"]  # edge gap larger
