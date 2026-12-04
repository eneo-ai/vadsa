import pytest
import yaml
from pydantic import ValidationError

from vadsa.config import Settings
from vadsa.engine.nemo import CONFIG


def test_keys_are_comma_separated() -> None:
    settings = Settings(api_keys=" first, second ,,")
    assert settings.api_keys == {"first", "second"}


def test_production_refuses_to_start_without_keys() -> None:
    with pytest.raises(ValidationError, match="VADSA_API_KEYS"):
        Settings(environment="production")


def test_production_refuses_the_fake_engine() -> None:
    with pytest.raises(ValidationError, match="fake"):
        Settings(environment="production", api_keys="key", engine="fake")


def test_the_wall_clock_backstop_outlasts_the_audio_limit() -> None:
    # a live session sends its audio in real time, so a shorter backstop would end it first
    with pytest.raises(ValidationError, match="VADSA_MAX_SESSION_WALL_SECONDS"):
        Settings(
            environment="development",
            engine="fake",
            max_session_seconds=3600,
            max_session_wall_seconds=3600,
        )


def test_development_may_run_without_keys() -> None:
    assert Settings(environment="development", engine="fake").api_keys == frozenset()


@pytest.mark.parametrize(
    "field", ["stream_chunk_seconds", "stream_left_padding_seconds", "stream_right_padding_seconds"]
)
def test_stream_timing_settings_must_be_finite(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Settings(environment="development", **{field: float("inf")})


def test_the_streaming_config_needs_no_compiler_at_run_time() -> None:
    # NeMo's fusion models (per-stream biasing, an n-gram LM, a boosting tree) advance
    # through Triton kernels on CUDA. Triton compiles them at run time with a C compiler
    # into a writable cache directory; the image has neither, so the first realtime step
    # would fail. No test here runs CUDA, so the config itself is checked.
    greedy = yaml.safe_load(CONFIG.read_text())["asr"]["decoding"]["greedy"]
    assert greedy["enable_per_stream_biasing"] is False
    assert greedy["ngram_lm_model"] is None
    tree = greedy["boosting_tree"]
    assert not any(
        tree[key]
        for key in ("model_path", "key_phrases_file", "key_phrases_list", "key_phrase_items_list")
    )
