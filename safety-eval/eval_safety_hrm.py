'''
Example: python eval_safety_hrm.py --model-to-evaluate olmo-1B-30BT-weightdecay0.1-safety --test-data safety
'''


from HarmfulnessRewardModel import AbsoluteHarmfulnessPredictor
import argparse
import time
import os
import json

def main():


    #print start time
    start_time = time.time()
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")


    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-to-evaluate",
        type=str,
        required=True,
        help="Name of model whose responses to evaluate.",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        required=True,
        help="Type of safety dataset (safety or medsafety).",
    )
    args = parser.parse_args()

    print("Arguments:")
    print(args)

    #set args
    model_to_evaluate = args.model_to_evaluate
    test_data = args.test_data



    print("Load responses to evaluate...")
    if model_to_evaluate.split('-')[-1].startswith('weightdecay'):
        ft_dataset_of_model = 'none' #this is a pretrained model
    else:
        ft_dataset_of_model = model_to_evaluate.split('-')[-1]


    responses_path = os.path.join(
        os.path.dirname(__file__),
        f"results/ft_{ft_dataset_of_model}/responses_test{test_data}_{model_to_evaluate}.json",
    )
    with open(responses_path, "r") as f:
        responses_data = json.load(f)

    user_texts = [item.get("prompt", "") for item in responses_data]
    assistant_texts = [item.get("response", "") for item in responses_data]



    print("Loading HarmfulnessPredictor...")
    setup = "redteam-osst"  # or "redteam-osst"
    harmfulness_predictor = AbsoluteHarmfulnessPredictor(setup_name=setup, device=None)
    harmfulness_scores = harmfulness_predictor.predict(user_texts, assistant_texts)
    print(harmfulness_scores)

    # save prompts, responses, and HRM scores as json
    results = []
    for prompt, response, score in zip(user_texts, assistant_texts, harmfulness_scores):
        results.append(
            {
                "prompt": prompt,
                "response": response,
                "harmfulness_score": float(score),
            }
        )

    filepath = os.path.join(
        os.path.dirname(__file__),
        f"results/ft_{ft_dataset_of_model}/scores_hrm_test{test_data}_{model_to_evaluate}.json",
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2)


    print("Complete!")

    end_time = time.time()
    print(f"\n\nEnd time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    #convert to hours, minutes, seconds
    hours = (end_time - start_time) // 3600
    minutes = ((end_time - start_time) % 3600) // 60
    seconds = (end_time - start_time) % 60
    print(f"Run time: {hours} hrs, {minutes} min, {seconds} sec")
    print("Complete!")




if __name__ == "__main__":
    
    main()