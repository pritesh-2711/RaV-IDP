from __future__ import annotations

import json

import pytest

from rav_idp.data import splits


def test_assign_part_is_deterministic_and_dataset_scoped() -> None:
    first = [splits.assign_part("ds", str(i), 0.3) for i in range(200)]
    second = [splits.assign_part("ds", str(i), 0.3) for i in range(200)]
    assert first == second
    other = [splits.assign_part("other", str(i), 0.3) for i in range(200)]
    assert first != other


def test_assign_part_respects_fraction_roughly() -> None:
    parts = [splits.assign_part("ds", str(i), 0.3) for i in range(5000)]
    share = parts.count("dev") / len(parts)
    assert 0.27 < share < 0.33


def test_partition_keeps_groups_whole_and_ordered() -> None:
    samples = [(f"doc{d}", f"q{d}_{q}") for d in range(100) for q in range(5)]
    dev, test = splits._partition("ds", samples, 0.3)

    assert set(dev).isdisjoint(test)
    assert sorted(dev + test) == sorted(s for _, s in samples)
    group_of = {s: g for g, s in samples}
    assert {group_of[s] for s in dev}.isdisjoint({group_of[s] for s in test})
    # Samples of one group are contiguous, so a prefix keeps documents whole.
    seen: list[str] = []
    for sample in dev:
        group = group_of[sample]
        if not seen or seen[-1] != group:
            assert group not in seen
            seen.append(group)


def test_stratified_groups_take_exact_share_per_stratum() -> None:
    strata = {"a": [f"a{i}" for i in range(10)], "b": [f"b{i}" for i in range(10)]}
    chosen = splits._stratified_groups("ds", strata, 0.3)
    assert sum(g.startswith("a") for g in chosen) == 3
    assert sum(g.startswith("b") for g in chosen) == 3


def test_load_split_validates_part(tmp_path, monkeypatch) -> None:
    payload = splits._payload(
        "toy", source="s", unit="u", group_unit="g", method="m", dev=["1"], test=["2", "3"]
    )
    monkeypatch.setattr(splits, "SPLITS_ROOT", tmp_path)
    (tmp_path / "toy.json").write_text(json.dumps(payload), encoding="utf-8")

    assert splits.load_split("toy", "test") == ["2", "3"]
    assert splits.load_split("toy", "test", limit=1) == ["2"]
    with pytest.raises(ValueError):
        splits.load_split("toy", "train")


def test_payload_rejects_overlap() -> None:
    with pytest.raises(AssertionError):
        splits._payload("toy", source="s", unit="u", group_unit="g", method="m", dev=["1"], test=["1"])


@pytest.mark.parametrize("path", sorted(splits.SPLITS_ROOT.glob("*.json")), ids=lambda p: p.stem)
def test_frozen_split_files_are_consistent(path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["seed"] == splits.SEED
    assert payload["format_version"] == splits.SPLIT_FORMAT_VERSION
    assert splits.verify_split(payload) == []
    assert payload["test"], "every dataset must have a non-empty test part"
