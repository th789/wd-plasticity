#!/usr/bin/env python3
"""
Download Meta Llama 3.1 8B Instruct locally, then run batched generation with vLLM.

Requirements:
  pip install -U huggingface_hub transformers vllm

Notes:
- The Hugging Face repo is: meta-llama/Llama-3.1-8B-Instruct
- This model is gated on Hugging Face, so you need a valid HF token with access.
- Set your token first, for example:
    export HF_TOKEN=hf_xxx
"""

print('Importing libraries...')
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
scratch_dir_llama3 = '/path_to_scratch_dir/hf_models'
LOCAL_DIR = scratch_dir_llama3
BATCH_SIZE = 32


def chunked(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def download_model(local_dir: str) -> str:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set. Export your Hugging Face token first."
        )

    local_dir = str(Path(local_dir).resolve())
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_ID} to {local_dir} ...")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=local_dir,
        token=hf_token,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print("Download complete.")
    return local_dir


def build_chat_prompts(tokenizer, prompts):
    formatted = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        formatted.append(text)
    return formatted


def main():
    # 1) Download model locally
    print('Downloading model...')
    model_path = download_model(LOCAL_DIR)

    # Example prompts; replace with your own list
    print('Generating prompts...')
    prompts = [
        f"Write one sentence about number {i}."
        for i in range(1, 101)
    ]

    print('Loading tokenizer...')
    # Load tokenizer so we can apply the chat template
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print('Initializing vLLM...')
    # 2) Initialize vLLM from the local folder
    llm = LLM(model=model_path)

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=128,
    )

    print('Running inference...')
    # 3) Run inference in batches of 32 and print outputs
    for batch_idx, prompt_batch in enumerate(chunked(prompts, BATCH_SIZE), start=1):
        print(f"\n=== Running batch {batch_idx} with {len(prompt_batch)} prompts ===")

        formatted_batch = build_chat_prompts(tokenizer, prompt_batch)
        outputs = llm.generate(formatted_batch, sampling_params)

        for original_prompt, output in zip(prompt_batch, outputs):
            generated_text = output.outputs[0].text
            print("\n---")
            print("PROMPT:")
            print(original_prompt)
            print("\nOUTPUT:")
            print(generated_text)

    print('Complete!')


if __name__ == "__main__":
    main()