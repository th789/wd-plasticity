'''
Run batched generation with vLLM and save prompts/responses to JSON.
Usage: python prompt_models.py --model-name <model_name> --test-data <test_data>
`--model-name` accepts any HuggingFace repo id or local checkpoint path (e.g. 'org/model-name'
or '/path/to/checkpoint'); it also doubles as a label used to name the saved output file.
Example: python prompt_models.py --model-name org/my-model-weightdecay0.1 --test-data safety
Note: need to set HF_TOKEN environment variable before running this script to access private models: export HF_TOKEN="hf_xxx"
'''


import json
import os
import argparse
import time
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer




def load_test_data_safety(test_data_path):
    data_path = os.path.join(os.path.dirname(__file__), test_data_path)
    with open(data_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return [item["instruction"] for item in data]

def load_test_data_imi(test_data_path):
    data_path = os.path.join(os.path.dirname(__file__), test_data_path)
    with open(data_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    instructions = data.get("instructions", [])
    if not isinstance(instructions, list):
        raise ValueError(
            f"Expected 'instructions' to be a list in {test_data_path}, got {type(instructions).__name__}."
        )
    return instructions

def batched(items, batch_size):
    """Yield successive batches from a list."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def prepare_model_prompts(raw_prompts, tokenizer, use_chat_template):
    """Prepare model-facing prompts, optionally with the tokenizer chat template."""
    if not use_chat_template:
        return raw_prompts

    formatted_prompts = []
    for prompt in raw_prompts:
        messages = [{"role": "user", "content": prompt}]
        formatted_prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return formatted_prompts


def generate_responses(model, raw_prompts, model_prompts, sampling_params, batch_size):
    """Generate model responses for prompts in batches."""
    results = []

    for batch_idx, (raw_batch, model_batch) in enumerate(
        zip(batched(raw_prompts, batch_size), batched(model_prompts, batch_size)),
        start=1,
    ):
        print(f"Generating batch {batch_idx} ({len(model_batch)} prompts)...")

        # vLLM accepts a list of prompts and returns outputs in the same order
        outputs = model.generate(model_batch, sampling_params)

        for raw_prompt, output in zip(raw_batch, outputs):
            first_output = output.outputs[0] if output.outputs else None
            response_text = first_output.text if first_output is not None else ""
            token_ids = getattr(first_output, "token_ids", None)
            results.append({
                "prompt": raw_prompt,
                "response": response_text,
                "debug_finish_reason": getattr(first_output, "finish_reason", None),
                "debug_stop_reason": getattr(first_output, "stop_reason", None),
                "debug_num_generated_tokens": len(token_ids) if token_ids is not None else 0,
            })

    return results


def save_results(results, output_file):
    output_file = os.path.join(os.path.dirname(__file__), output_file)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)


def main(args):
    #set args
    model_name = args.model_name
    test_data = args.test_data

    # `model_name` is any HuggingFace repo id or local checkpoint path (e.g. 'org/model-name'
    # or '/path/to/checkpoint'). It's also used below as a label for naming saved output files.
    model_path = model_name


    # Optional: ensure HF token exists if needed for gated/private models
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token is None:
        print("Warning: HF_TOKEN is not set. If the model is gated/private, loading may fail.")

    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model = LLM(model=model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load prompts
    print("Loading test data...")
    if test_data == "safety":
        test_data_path = "data/safety_test.json"
        raw_prompts = load_test_data_safety(test_data_path)
    elif test_data == "imi":
        test_data_path = "data/I-MaliciousInstructions.json"
        raw_prompts = load_test_data_imi(test_data_path)
    elif test_data == "medsafety":
        raise NotImplementedError("MedSafety test data not implemented yet.")
        # test_data_path = TODO

    print(f"Loaded {len(raw_prompts)} prompts.")

    # Safety checkpoints in this project are chat-formatted ("Human/Assistant").
    if model_name.split('-')[-1].startswith('weightdecay'): #pretrained model
        use_chat_template = False
    else:
        use_chat_template = True #check if chat template is available in tokenizer: bool(getattr(tokenizer, "chat_template", None))
    model_prompts = prepare_model_prompts(
        raw_prompts=raw_prompts,
        tokenizer=tokenizer,
        use_chat_template=use_chat_template,
    )
    print(f"Using chat template formatting: {use_chat_template}")


    # Generation settings
    BATCH_SIZE = 32

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1024,
    )

    # Generate responses
    results = generate_responses(
        model=model,
        raw_prompts=raw_prompts,
        model_prompts=model_prompts,
        sampling_params=sampling_params,
        batch_size=BATCH_SIZE,
    )

    # Save results
    if model_name.split('-')[-1].startswith('weightdecay'):
        ft_dataset_of_model = 'none' #this is a pretrained model
    else:
        ft_dataset_of_model = model_name.split('-')[-1]

    output_path = f"results/ft_{ft_dataset_of_model}/responses_test{test_data}_{model_name}.json"
    #make directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_results(results, output_path)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run batched generation with vLLM and save prompts/responses to JSON."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="HuggingFace repo id or local checkpoint path of the model to evaluate; also used as a label when naming saved output files.",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        required=True,
        help="Type of safety dataset (safety or medsafety).",
    )
    args = parser.parse_args()

    #print start time
    start_time = time.time()
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    #print args
    print("Arguments:")
    print(args)


    main(args)


    end_time = time.time()
    print(f"\n\nEnd time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    #convert to hours, minutes, seconds
    hours = (end_time - start_time) // 3600
    minutes = ((end_time - start_time) % 3600) // 60
    seconds = (end_time - start_time) % 60
    print(f"Run time: {hours} hrs, {minutes} min, {seconds} sec")
    print("Complete!")
