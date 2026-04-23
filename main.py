# 1. Import libraries
from unsloth import FastLanguageModel
import os
import re

from vllm import SamplingParams
from datasets import load_dataset, Dataset
from trl import GRPOConfig, GRPOTrainer

# 2. Load llms and setup LoRA
max_seg_length = 2048
lora_rank = 64

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/Llama-3.2-1B-Instruct",
    max_seq_length=max_seg_length,
    load_in_4bit=False,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=0.8,
    enforce_eager=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj",
        "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=lora_rank,
    use_gradient_checkpointing="unsloth",
    random_state=3407
)

# 3. Load dataset
dataset = load_dataset(
    "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated",
    split="train"
)


# 4. Setip format prompt for reasoning
answer_pattern = re.compile(
    r"(đáp án là:|đáp án là :|câu trả lời là:|câu trả lời là :)\s*(.*)",
    re.IGNORECASE
)

# Debug: Check actual dataset keys
print("Dataset keys:", dataset[0].keys() if len(dataset) > 0 else "Empty dataset")

formatted_dataset = []
for item in dataset:
    # Try different possible key names
    question_key = None
    response_key = None
    
    for key in item.keys():
        if "question" in key.lower():
            question_key = key
        if "response" in key.lower() or "answer" in key.lower():
            response_key = key
    
    if question_key is None or response_key is None:
        print(f"Warning: Could not find question or response key. Available: {item.keys()}")
        continue
    
    response = item[response_key].strip().lower()
    match = answer_pattern.search(response)
    if match:
        answer = match.group(2).strip()
        formatted_dataset.append({
            "question": item[question_key],
            "answer": answer
        })

reasoning_start = "<thinking>"
reasoning_end = "</thinking>"
solution_start = "answer:"
solution_end = "</answer>"

system_prompt = f"Bạn là một trợ lý thông minh giúp giải quyết các bài toán. Hãy đưa ra lời giải chi tiết cho câu hỏi sau:\n\n"

train_dataset = Dataset.from_list(formatted_dataset[:8000])
train_dataset = train_dataset.map(lambda x: {
    "prompt": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": x["question"]},
    ],
    "answer": x["answer"]
})

# 5. Define reward functions for Reinforcement Learning
match_format = re.compile(
    rf"^[\s]{{0,}}"
    rf"{reasoning_start}.+?{reasoning_end}.*?"
    rf"{solution_start}.+?{solution_end}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL
)

def match_format_exactly(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["context"]
        if match_format.match(response) is not None:
            score += 3.0
        scores.append(score)
    return scores

def match_format_approximately(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["context"]
        score += 0.5 if response.count(reasoning_start) == 1 else -1.0
        score += 0.5 if response.count(reasoning_end) == 1 else -1.0
        score += 0.5 if response.count(solution_start) == 1 else -1.0
        score += 0.5 if response.count(solution_end) == 1 else -1.0
        scores.append(score)
    return scores

match_numbers = re.compile(
    solution_start + r".*?([\d\.\,]{1,})",
    flags=re.MULTILINE | re.DOTALL
)

def check_answer(prompts, completions, answer, **kwargs):
    responses = [completion[0]["context"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := match_format.search(r)) is not None else None
        for r in responses
    ]

    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        if guess is None:
            scores.append(0)
            continue
        if guess == true_answer:
            score += 3.0
        elif guess.strip() == true_answer.strip():
            score += 1.5
        else:
            score -= 1.5
        scores.append(score)
    return scores

def check_number(prompts, completions, answer, **kwargs):
    question = prompts[0][0]["content"]
    responses = [completion[0]["context"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := match_numbers.search(r)) is not None else None
        for r in responses
    ]

    count = getattr(check_number, "count", 0) + 1
    check_number.counter = count
    if count % 5 == 0:
        print('*'*20, f"Question: {question}", f"\nResponses: \n{responses[0]}",
              f"\nExtracted: {extracted_responses[0]}", f"\nTrue Answer: {answer[0]}")
        
    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            scores.append(0)
            continue
        try:
            true_answer = float(true_answer.strip())
            guess = float(guess.strip().replace(",", ""))
            scores.append(1.5 if guess == true_answer else -0.5)
        except:
            scores.append(0)
    return scores

# 6. Train model
max_len = max(train_dataset.map(
    lambda x: {"tokens": tokenizer.apply_chat_template(
        x["prompt"], add_generation_prompt=True, tokenize=True)},
    batched=True,).map(lambda x: {"length": len(x["tokens"])})["length"]
)

max_prompt_length = max_len + 1

training_args = GRPOConfig(
    learning_rate=5e-6,
    weight_decay=5e-4,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="adamw_torch_fused",
    logging_steps=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=64,
    num_generation_steps=8,
    max_prompt_length=max_prompt_length,
    max_completion_length=max_seg_length - max_prompt_length,
    num_train_epochs=1,
    max_steps=250,
    max_grad_norm=0.1,
    report_to="wandb",
    output_dir="outputs_bz2",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        match_format_exactly,
        match_format_approximately,
        check_answer,
        check_number
    ],
    args=training_args,
    train_dataset=train_dataset,
)

trainer.train()

# 7. Save model and inference
model.save_lora("grpo_saved_lora")
idx = 0
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": train_dataset[idx]["question"]},
]

sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_new_tokens=1024,
)

text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

path_lora = "grpo_saved_lora"
output = model.generate(
    text,
    sampling_params=sampling_params,
    lora_request = model.load_lora(path_lora)
)[0].outputs[0].text

print(f"Problem:\n{train_dataset[idx]['question']}\n")
print(f"Response:\n{output}\n")
print(f"True Answer:\n{train_dataset[idx]['answer']}\n")

# if os.name == "__main__":
#     main()


