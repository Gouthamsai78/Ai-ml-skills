# SKILL: TRL SFTTrainer — Supervised Fine-Tuning

**Source:** https://huggingface.co/docs/trl/en/sft_trainer  
**Version:** TRL v1.4.0  
**Trigger:** Whenever the task involves fine-tuning / instruction-tuning / SFT of a language model using HuggingFace TRL.

---

## 0. WHAT THIS SKILL COVERS

Everything needed to take a pretrained language model and fine-tune it end-to-end using TRL's `SFTTrainer`:

- Installation & imports
- All supported dataset formats
- Core SFT theory (loss, masking)
- `SFTTrainer` constructor: every parameter
- `SFTConfig`: every parameter group explained
- Training recipes: minimal, PEFT/LoRA, instruction-tuning, VLM, tool-calling
- Loss types (NLL, DFT, chunked-NLL)
- Packing, padding-free, assistant-only loss
- Logging & metrics
- Saving, pushing to Hub, resuming
- Memory & speed integrations (Liger, Unsloth, RapidFire)
- Common gotchas & best practices

---

## 1. INSTALLATION

```bash
pip install trl datasets transformers accelerate peft
# Optional speed/memory boosts:
pip install liger-kernel   # Liger Kernel
pip install unsloth        # Unsloth (includes custom CUDA kernels)
```

---

## 2. MINIMAL IMPORTS

```python
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from peft import LoraConfig, AutoPeftModelForCausalLM
import torch
```

---

## 3. SUPPORTED DATASET FORMATS

SFTTrainer accepts four interchangeable formats. Pick whichever fits your data.

### 3a. Standard Language Modeling
```python
{"text": "The sky is blue."}
```

### 3b. Conversational Language Modeling
```python
{"messages": [
    {"role": "user",      "content": "What color is the sky?"},
    {"role": "assistant", "content": "It is blue."}
]}
```
→ Chat template is applied automatically.

### 3c. Standard Prompt-Completion
```python
{"prompt": "The sky is", "completion": " blue."}
```
→ Loss computed on completion only by default.

### 3d. Conversational Prompt-Completion
```python
{
  "prompt":     [{"role": "user",      "content": "What color is the sky?"}],
  "completion": [{"role": "assistant", "content": "It is blue."}]
}
```

### 3e. Custom Format → Preprocess to Standard
If your dataset has non-standard columns, map it:
```python
from datasets import load_dataset

dataset = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en")

def preprocess(example):
    return {
        "prompt": [{"role": "user", "content": example["Question"]}],
        "completion": [{"role": "assistant",
                        "content": f"<think>{example['Complex_CoT']}</think>{example['Response']}"}],
    }

dataset = dataset.map(preprocess, remove_columns=["Question", "Response", "Complex_CoT"])
```

### 3f. Vision-Language Model Dataset
Needs an `image` column (single image) or `images` column (list):
```python
# Single image per sample:
{"messages": [...], "image": <PIL.Image>}

# Multiple images per sample:
{"messages": [...], "images": [<PIL.Image>, <PIL.Image>]}
```
Example HF dataset: `trl-lib/llava-instruct-mix`

### 3g. Tool-Calling Dataset
Must include both `messages` (with `tool_calls` and `tool` role entries) and a `tools` column (JSON schemas of available tools).

---

## 4. SFT THEORY (WHAT HAPPENS UNDER THE HOOD)

### Loss Function
Token-level cross-entropy (negative log-likelihood):

```
L_SFT(θ) = - Σ_{t=1}^{T} log p_θ(y_t | y_{<t})
```

- Padding tokens are masked with `-100` (ignored in loss).
- When prompt-completion datasets are used, prompt tokens are masked by default.

### Label Shifting
- Input sequence is shifted right by 1 to form target labels.
- The model predicts the *next* token at each position.

### Loss Types (set via `loss_type` in SFTConfig)
| `loss_type`     | Description |
|-----------------|-------------|
| `"nll"`         | Standard NLL (default) |
| `"dft"`         | Dynamic Fine-Tuning — improves generalization via reward rectification (paper: arXiv 2508.05629) |
| `"chunked_nll"` | Same math as NLL but memory-efficient: drops `-100` positions before `lm_head` and processes cross-entropy in chunks. **Not compatible with Liger Kernel.** Under FSDP2, set `fsdp_reshard_after_forward false` in accelerate config. |

---

## 5. `SFTTrainer` — CONSTRUCTOR REFERENCE

```python
SFTTrainer(
    model,                      # str (HF model id or path) | PreTrainedModel | PeftModel
    args=None,                  # SFTConfig | TrainingArguments
    data_collator=None,         # Custom collator. Default: DataCollatorForLanguageModeling
                                # (or DataCollatorForVisionLanguageModeling for VLMs)
    train_dataset=None,         # Dataset | IterableDataset
    eval_dataset=None,          # Dataset | IterableDataset | dict[str, Dataset]
    processing_class=None,      # Tokenizer | Processor. Auto-loaded if None.
    compute_loss_func=None,     # Custom loss: fn(outputs, labels, num_items_in_batch) → loss
    compute_metrics=None,       # fn(EvalPrediction) → dict
    callbacks=None,             # list[TrainerCallback]
    optimizers=(None, None),    # (optimizer, lr_scheduler) tuple
    optimizer_cls_and_kwargs=None,  # (OptClass, kwargs) — overrides optim/optim_args in args
    preprocess_logits_for_metrics=None,  # fn(logits, labels) → logits
    peft_config=None,           # PeftConfig (e.g. LoraConfig). Wraps model for adapter training.
    formatting_func=None,       # fn(dict) → str. Converts dataset to language-modeling format.
)
```

**Key rules:**
- `model` as a string loads via `AutoModelForCausalLM.from_pretrained` with `model_init_kwargs`.
- Only **causal** language models are supported (no encoder-only).
- For MoE models: set `output_router_logits=True` in model config to include auxiliary/load-balancing loss.
- `data_collator`: custom collators must truncate before padding (trainer does NOT truncate post-collation).
- `processing_class` must have a `pad_token`; if missing, `eos_token` is used as fallback.

---

## 6. `SFTConfig` — FULL PARAMETER REFERENCE

`SFTConfig` inherits from `TrainingArguments`. Below are all groups.

### 6a. Model Control
```python
SFTConfig(
    model_init_kwargs={"dtype": torch.bfloat16},  # Any from_pretrained() kwarg
    # For MoE: model_init_kwargs={"output_router_logits": True}
    chat_template_path="HuggingFaceTB/SmolLM3-3B",  # HF repo, local dir, or .jinja file path
)
```

### 6b. Data Preprocessing
```python
SFTConfig(
    dataset_text_field="text",     # Column with text data (default: "text")
    dataset_kwargs={"skip_prepare_dataset": False},  # VLMs auto-set this to True
    dataset_num_proc=4,            # Parallel preprocessing workers
    eos_token="<|im_end|>",        # Override EOS token (needed for some base models)
    max_length=1024,               # Truncate to this length (None = no truncation)
    truncation_mode="keep_start",  # Only "keep_start" supported ("keep_end" deprecated)
    shuffle_dataset=False,
)
```

### 6c. Packing
```python
SFTConfig(
    packing=True,                  # Pack multiple examples into one sequence
    packing_strategy="bfd",        # "bfd" (best-fit decreasing, truncates overflow)
                                   # "bfd_split" (splits overflow sequences)
                                   # "wrapped" (aggressive, cuts mid-sequence)
    padding_free=False,            # No padding; requires FlashAttention 2/3
                                   # Auto-enabled when packing="bfd"
    pad_to_multiple_of=None,       # Pad sequence length to multiple of this value
    eval_packing=None,             # None = same as packing
)
```

### 6d. Loss / Training Objective
```python
SFTConfig(
    completion_only_loss=None,     # None: auto (True for prompt-completion, False for LM)
                                   # True: loss on completion only
                                   # False: loss on full sequence
    assistant_only_loss=False,     # True: loss only on assistant turns (conversational datasets)
                                   # Requires {% generation %}/{% endgeneration %} in chat template
                                   # TRL auto-patches Qwen3 and known families
    loss_type="nll",               # "nll" | "dft" | "chunked_nll"
    label_smoothing_factor=0.0,
)
```

### 6e. Core Training Hyperparameters
```python
SFTConfig(
    output_dir="./my_model",
    num_train_epochs=3.0,
    max_steps=-1,                  # Overrides num_train_epochs if > 0
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=2e-5,            # Default 2e-5 (SFT default, not 5e-5 like TrainingArguments)
    lr_scheduler_type="linear",    # "linear" | "cosine" | "cosine_with_restarts" | ...
    lr_scheduler_kwargs=None,
    warmup_steps=0,                # Or use warmup_ratio
    warmup_ratio=None,
    weight_decay=0.0,
    max_grad_norm=1.0,
    average_tokens_across_devices=True,
)
```

### 6f. Optimizer
```python
SFTConfig(
    optim="adamw_torch_fused",     # Optimizer name
    optim_args=None,
    optim_target_modules=None,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-8,
)
```

### 6g. Precision & Compilation
```python
SFTConfig(
    bf16=None,      # True if fp16 not set (SFT default). Set explicitly to True/False.
    fp16=False,
    bf16_full_eval=False,
    fp16_full_eval=False,
    tf32=None,
    torch_compile=False,
    torch_compile_backend=None,
    torch_compile_mode=None,
)
```

### 6h. Memory Efficiency
```python
SFTConfig(
    gradient_checkpointing=True,           # Default True (saves memory at speed cost)
    gradient_checkpointing_kwargs=None,
    activation_offloading=False,           # Offload activations to CPU
    use_liger_kernel=False,                # Enable Liger Kernel (faster, less VRAM)
    liger_kernel_config=None,
    torch_empty_cache_steps=None,
    auto_find_batch_size=False,
)
```

### 6i. Logging
```python
SFTConfig(
    logging_strategy="steps",
    logging_steps=10,              # Default 10 (not 500 like TrainingArguments)
    logging_first_step=False,
    log_level="passive",
    log_level_replica="warning",
    logging_nan_inf_filter=True,
    include_num_input_tokens_seen="no",
    disable_tqdm=None,
    report_to="none",              # "wandb" | "tensorboard" | "trackio" | "none"
    run_name=None,
    project="huggingface",
)
```

### 6j. Evaluation
```python
SFTConfig(
    eval_strategy="no",            # "no" | "steps" | "epoch"
    eval_steps=None,
    eval_delay=0,
    eval_on_start=False,
    eval_accumulation_steps=None,
    batch_eval_metrics=False,
    prediction_loss_only=False,
    eval_do_concat_batches=True,
)
```

### 6k. Saving & Hub
```python
SFTConfig(
    save_strategy="steps",         # "no" | "steps" | "epoch"
    save_steps=500,
    save_total_limit=None,
    save_only_model=False,
    push_to_hub=False,
    hub_model_id=None,
    hub_token=None,
    hub_private_repo=None,
    hub_strategy="every_save",
    hub_always_push=False,
    hub_revision=None,
    load_best_model_at_end=False,
    metric_for_best_model=None,
    greater_is_better=None,
)
```

### 6l. Distributed Training
```python
SFTConfig(
    deepspeed=None,                # Path to DeepSpeed config JSON or dict
    fsdp=None,                     # FSDP options
    fsdp_config=None,
    ddp_find_unused_parameters=None,
    ddp_backend=None,
    ddp_timeout=1800,
    parallelism_config=None,
)
```

### 6m. Misc
```python
SFTConfig(
    seed=42,
    data_seed=None,
    dataloader_num_workers=0,
    dataloader_pin_memory=True,
    dataloader_prefetch_factor=None,
    remove_unused_columns=True,
    full_determinism=False,
    use_cpu=False,
    resume_from_checkpoint=None,
    ignore_data_skip=False,
)
```

**SFTConfig defaults that differ from `TrainingArguments`:**
| Parameter | SFTConfig Default | TrainingArguments Default |
|-----------|-------------------|---------------------------|
| `logging_steps` | 10 | 500 |
| `gradient_checkpointing` | True | False |
| `bf16` | True (if fp16 not set) | False |
| `learning_rate` | 2e-5 | 5e-5 |

---

## 7. COMPLETE TRAINING RECIPES

### 7a. Minimal (1-line, no config)
```python
from trl import SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

### 7b. Full Config (Production-grade)
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset
import torch

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(
        output_dir="./qwen3-finetuned",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        packing=True,
        max_length=2048,
        assistant_only_loss=True,
        report_to="wandb",
        output_dir="qwen3-sft",
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
    eval_dataset=load_dataset("trl-lib/Capybara", split="test"),
)
trainer.train()
```

### 7c. PEFT / LoRA (Parameter-efficient)
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset
from peft import LoraConfig

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(
        output_dir="qwen3-lora",
        learning_rate=1e-4,   # Higher LR recommended for adapters
        num_train_epochs=3,
        bf16=True,
        gradient_checkpointing=True,
        packing=True,
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    ),
)
trainer.train()
```

### 7d. Continue Training Existing LoRA Adapter
```python
from peft import AutoPeftModelForCausalLM
from datasets import load_dataset
from trl import SFTTrainer

model = AutoPeftModelForCausalLM.from_pretrained(
    "trl-lib/Qwen3-4B-LoRA",
    is_trainable=True,
)
trainer = SFTTrainer(
    model=model,
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

### 7e. Instruction Tuning (Base → Instruct)
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B-Base",
    args=SFTConfig(
        output_dir="Qwen3-0.6B-Instruct",
        chat_template_path="HuggingFaceTB/SmolLM3-3B",  # Inject chat template
        # For base models that already have a chat template but need EOS aligned:
        # eos_token="<|im_end|>",
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

After training, run inference:
```python
from transformers import pipeline

pipe = pipeline("text-generation", model="Qwen3-0.6B-Instruct/checkpoint-5000")

# Structured format (recommended):
prompt = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
response = pipe(prompt)
print(response[0]["generated_text"])
# [{'role': 'user', ...}, {'role': 'assistant', 'content': 'Paris.'}]
```

### 7f. Vision-Language Model (VLM)
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    args=SFTConfig(
        output_dir="qwen-vl-finetuned",
        max_length=None,    # REQUIRED: avoids truncating image tokens
    ),
    train_dataset=load_dataset("trl-lib/llava-instruct-mix", split="train"),
)
trainer.train()
```
> ⚠️ Always set `max_length=None` for VLMs. Truncation can remove image tokens and crash training.

### 7g. Tool Calling
```python
# Dataset must contain:
#   - "messages": conversation including tool_calls + tool-role messages
#   - "tools": JSON schema list of available tools

from trl import SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("your-tool-calling-dataset", split="train"),
)
trainer.train()
```

### 7h. Custom Loss Loading (bfloat16 + DFT loss)
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset
import torch

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(
        output_dir="qwen3-dft",
        model_init_kwargs={"dtype": torch.bfloat16},
        loss_type="dft",                # Dynamic Fine-Tuning loss
        assistant_only_loss=True,
        completion_only_loss=True,
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

### 7i. Memory-Efficient with Liger Kernel
```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(
        output_dir="qwen3-liger",
        use_liger_kernel=True,    # +20% throughput, -60% VRAM
        bf16=True,
        packing=True,
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

---

## 8. TRAINER METHODS

```python
# Start training (or resume from checkpoint)
trainer.train(
    resume_from_checkpoint=None,   # str (path) | True (load last checkpoint in output_dir)
    trial=None,
    ignore_keys_for_eval=None,
)

# Save model locally
trainer.save_model(output_dir="./saved_model")
# Reload with: AutoModelForCausalLM.from_pretrained("./saved_model")

# Push to HuggingFace Hub
trainer.push_to_hub(
    commit_message="End of training",
    blocking=True,
    token=None,
    revision=None,
)
```

---

## 9. LOGGED METRICS DURING TRAINING

| Metric | Description |
|--------|-------------|
| `global_step` | Total optimizer steps taken |
| `epoch` | Current epoch (based on dataset iteration) |
| `num_tokens` | Total tokens processed |
| `loss` | Avg cross-entropy loss over non-masked tokens (current log interval) |
| `entropy` | Avg entropy of model's predicted token distribution |
| `mean_token_accuracy` | Fraction of non-masked tokens where top-1 prediction = ground truth |
| `learning_rate` | Current LR (may change with scheduler) |
| `grad_norm` | L2 norm of gradients before clipping |

---

## 10. KEY INTEGRATIONS

### Liger Kernel
- 20% faster multi-GPU throughput, 60% less VRAM
- Works with FlashAttention, FSDP, DeepSpeed
- Enable: `use_liger_kernel=True` in SFTConfig
- ⚠️ Incompatible with `loss_type="chunked_nll"`

### Unsloth
- Up to 2× faster, 70% less VRAM
- Supports Llama, Mistral, Gemma, DeepSeek, etc.
- HF-compatible workflow
- See: https://huggingface.co/docs/trl/en/unsloth_integration

### RapidFire AI
- Launch multiple SFT configs simultaneously on a single GPU
- See live learning curves, stop underperformers, clone promising runs
- See: https://huggingface.co/docs/trl/en/rapidfire_integration

### DeepSpeed
- ZeRO-1/2/3 sharding for large-model training
- Pass `deepspeed="ds_config.json"` in SFTConfig
- See: https://huggingface.co/docs/trl/en/deepspeed_integration

---

## 11. COMMON GOTCHAS & BEST PRACTICES

| Situation | What to do |
|-----------|-----------|
| Training adapters (LoRA) | Use `learning_rate=1e-4` (higher than full fine-tune) |
| VLM training crashes | Set `max_length=None` in SFTConfig |
| Base model without chat template | Set `chat_template_path` in SFTConfig |
| Base model WITH chat template but wrong EOS | Set `eos_token="<\|im_end\|>"` in SFTConfig |
| `assistant_only_loss=True` not working | Chat template must have `{% generation %}` / `{% endgeneration %}` markers. TRL auto-patches Qwen3. |
| OOM during training | Enable `gradient_checkpointing=True`, reduce batch size, use `packing=True`, use `loss_type="chunked_nll"`, or enable `use_liger_kernel=True` |
| Want to skip dataset preprocessing | Set `dataset_kwargs={"skip_prepare_dataset": True}` (must provide tokenized `input_ids`) |
| MoE auxiliary loss not contributing | Set `output_router_logits=True` in `model_init_kwargs` |
| FSDP2 + chunked_nll slowness | Add `fsdp_reshard_after_forward false` to accelerate config |
| Repeating small quotes from packing | Use `packing_strategy="bfd_split"` to avoid mid-sequence cuts |
| Multi-GPU | Use `accelerate launch` with `SFTConfig(ddp_find_unused_parameters=False)` |

---

## 12. QUICK DECISION TREE

```
Do you have labeled input-output pairs?
  └─ YES → Use SFTTrainer (this skill)
  └─ NO  → Consider GRPO / DPO / RLOO trainers

Full fine-tune or adapters?
  ├─ Full fine-tune → Pass model string directly, set learning_rate=2e-5
  └─ Adapters (LoRA) → Pass peft_config=LoraConfig(...), set learning_rate=1e-4

What's your dataset format?
  ├─ Plain text corpus → Standard LM format {"text": "..."}
  ├─ Instruction pairs → Conversational format {"messages": [...]}
  ├─ Prompt + answer   → Prompt-completion format {"prompt": ..., "completion": ...}
  └─ Images + text     → VLM format with "image"/"images" column

Want to train only on model responses (not user prompts)?
  ├─ Conversational dataset → assistant_only_loss=True
  └─ Prompt-completion dataset → completion_only_loss=True (default)

Memory constrained?
  ├─ Use gradient_checkpointing=True (default)
  ├─ Use packing=True
  ├─ Use use_liger_kernel=True
  ├─ Use loss_type="chunked_nll"
  └─ Use LoRA adapter training
```

---

## 13. FULL REFERENCE LINKS

- SFT Trainer docs: https://huggingface.co/docs/trl/en/sft_trainer
- Dataset formats: https://huggingface.co/docs/trl/en/dataset_formats
- Chat templates: https://huggingface.co/docs/trl/en/chat_templates
- Reducing memory: https://huggingface.co/docs/trl/en/reducing_memory_usage
- PEFT integration: https://huggingface.co/docs/trl/en/peft_integration
- Liger Kernel: https://huggingface.co/docs/trl/en/liger_kernel_integration
- Unsloth: https://huggingface.co/docs/trl/en/unsloth_integration
- DeepSpeed: https://huggingface.co/docs/trl/en/deepspeed_integration
- Distributing training: https://huggingface.co/docs/trl/en/distributing_training
- DFT paper: https://huggingface.co/papers/2508.05629
