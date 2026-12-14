"""The vision backend patches mlx-vlm's private internals; these tests pin what it relies on.

No model is loaded: they only look at the installed package.
"""

from __future__ import annotations

import importlib.metadata

import pytest

pytest.importorskip("mlx_vlm")

from silica_engine.modalities import vision_backend as vb
from silica_engine.modalities.kinds import UnsupportedModel


def test_every_patched_mlx_vlm_attribute_exists_in_the_installed_version() -> None:
    assert vb.missing_patched_attributes() == []


def test_the_installed_mlx_vlm_is_inside_the_supported_range() -> None:
    vb.require_supported_mlx_vlm()
    installed = vb._release(importlib.metadata.version("mlx-vlm"))
    assert vb.MLX_VLM_MIN <= installed < vb.MLX_VLM_MAX_EXCLUSIVE


def test_batch_generator_still_numbers_requests_by_uid_count() -> None:
    import inspect  # noqa: PLC0415

    from mlx_vlm.generate import ar  # noqa: PLC0415

    assert "uid_count" in inspect.getsource(ar.BatchGenerator.__init__)


@pytest.mark.parametrize(
    ("version", "release"),
    [("0.8.4", (0, 8, 4)), ("0.9.0.post1", (0, 9, 0)), ("1.0rc1", (1, 0)), ("0.8", (0, 8))],
)
def test_release_reads_the_numeric_prefix(version: str, release: tuple[int, ...]) -> None:
    assert vb._release(version) == release


@pytest.mark.parametrize("version", ["0.8.3", "0.9.0", "1.2.0"])
def test_an_unsupported_version_is_refused_with_the_range(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    with pytest.raises(vb.IncompatibleMlxVlm, match=rf"mlx-vlm {version} is not supported.*<0\.9"):
        vb.require_supported_mlx_vlm()


def test_a_missing_internal_is_named_in_the_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        vb,
        "PATCHED_ATTRIBUTES",
        (*vb.PATCHED_ATTRIBUTES, "mlx_vlm.generate.ar:GenerationBatch.gone"),
    )
    with pytest.raises(vb.IncompatibleMlxVlm, match=r"GenerationBatch\.gone"):
        vb.require_supported_mlx_vlm()


def test_installers_refuse_before_patching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.9.0")
    for install in (
        vb.install_deepstack_merge,
        vb.install_prefix_reuse,
        vb.install_reply_harvest,
        vb.install_deferred_harvest,
    ):
        with pytest.raises(vb.IncompatibleMlxVlm):
            install()


def test_the_refusal_is_one_the_engine_entry_turns_into_a_refuse_frame() -> None:
    assert issubclass(vb.IncompatibleMlxVlm, UnsupportedModel)
