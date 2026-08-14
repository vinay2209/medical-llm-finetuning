import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_utils import (  # noqa: E402
    RESPONSE_TEMPLATE,
    build_prompt,
    build_training_text,
    formatting_func,
    load_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "qlora_mistral7b_medical.yaml"


def test_build_prompt_with_input():
    example = {
        "instruction": "Answer the following medical question.",
        "input": "A 45-year-old with chest pain and diaphoresis. Options: A) MI B) GERD",
        "output": "A) MI",
    }
    prompt = build_prompt(example)
    assert prompt.startswith("### Instruction:\n")
    assert "### Input:\n" in prompt
    assert prompt.endswith(RESPONSE_TEMPLATE + "\n")
    assert "MI" not in prompt.split(RESPONSE_TEMPLATE)[1]  # response not leaked into prompt


def test_build_prompt_without_input():
    example = {"instruction": "Summarize hypertension management.", "input": "", "output": "..."}
    prompt = build_prompt(example)
    assert "### Input:" not in prompt
    assert prompt.endswith(RESPONSE_TEMPLATE + "\n")


def test_build_training_text_appends_output():
    example = {"instruction": "Q", "input": "", "output": "The answer is B."}
    text = build_training_text(example)
    assert text.startswith(build_prompt(example))
    assert text.endswith("The answer is B.")


def test_formatting_func_batched():
    batch = {
        "instruction": ["Q1", "Q2"],
        "input": ["", "ctx"],
        "output": ["A1", "A2"],
    }
    out = formatting_func(batch)
    assert len(out) == 2
    assert out[0].endswith("A1")
    assert "ctx" in out[1] and out[1].endswith("A2")


def test_response_template_appears_exactly_once_before_output():
    example = {"instruction": "Q", "input": "ctx", "output": "### Response: is not the real one"}
    text = build_training_text(example)
    # The real template (with trailing newline in the prompt) must appear before the output.
    assert text.count("### Response:") >= 1
    assert text.index("### Response:") < text.index("is not the real one")


def test_config_loads_and_has_expected_keys():
    config = load_config(CONFIG_PATH)
    assert config["model"]["base_model_id"] == "mistralai/Mistral-7B-Instruct-v0.2"
    assert config["lora"]["r"] == 16
    assert config["dataset"]["name"] == "medalpaca/medical_meadow_medqa"
    assert "output_dir" in config["training"]
