from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

model, tok = FastLanguageModel.from_pretrained(
    model_name="modeli/baza",   # mapa preuzeta s --revision
    max_seq_length=1024,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=42, max_seq_length=1024,
)

def u_tekst(red):
    return {"text": tok.apply_chat_template(
        red["messages"], tokenize=False,
        add_generation_prompt=False)}

ds = load_dataset("json", data_files={
    "train": "podaci/train.jsonl", "val": "podaci/val.jsonl"})
ds = ds.map(u_tekst)
print(ds["train"][0]["text"])   # pogledaj prije treninga

trainer = SFTTrainer(
    model=model, processing_class=tok,
    train_dataset=ds["train"], eval_dataset=ds["val"],
    args=SFTConfig(
        max_length=1024, output_dir="izlaz/kvaka",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=3, learning_rate=2e-4, warmup_steps=9,
        optim="adamw_8bit", logging_steps=1, seed=42,
        eval_strategy="steps", eval_steps=15,
        save_strategy="steps", save_steps=15,
        save_total_limit=3, dataset_num_proc=1,
    ),
)
trainer.train()

model.save_pretrained("izlaz/adapter")
tok.save_pretrained("izlaz/adapter")
model.save_pretrained_merged("izlaz/spojeno", tok,
                             save_method="merged_16bit")
