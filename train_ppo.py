import os

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import prompts
from reward import reward_function


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "sshleifer/tiny-gpt2"
    cache_dir = "./.hf_cache"

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir).to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=1e-5)

    print("Starting tiny PPO-like training...")

    for prompt in prompts:
        optimizer.zero_grad()

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=True,
                top_k=50,
                pad_token_id=tokenizer.eos_token_id,
            )[0]

        response_ids = generated[input_len:]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        reward = float(reward_function(response_text))

        if response_ids.numel() == 0:
            continue

        outputs = model(input_ids=generated.unsqueeze(0).to(device))
        logits = outputs.logits[:, :-1, :]
        targets = generated.unsqueeze(0).to(device)[:, 1:]

        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        start_index = input_len - 1
        generated_log_probs = token_log_probs[:, start_index:]
        loss = -(reward * generated_log_probs.mean())

        loss.backward()
        optimizer.step()

        print(f"prompt: {prompt}")
        print(f"response: {response_text}")
        print(f"reward: {reward:.2f} | loss: {loss.item():.4f}")
        print("-" * 40)

    os.makedirs("./ppo-model", exist_ok=True)
    model.save_pretrained("./ppo-model")
    tokenizer.save_pretrained("./ppo-model")
    print("Training done. Saved to ./ppo-model")


if __name__ == "__main__":
    main()
