from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
SAVE_DIR = "SmolLM3-3B-FP8-Dynamic"

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

recipe = QuantizationModifier(
    targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]
)
oneshot(model=model, recipe=recipe)

model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
