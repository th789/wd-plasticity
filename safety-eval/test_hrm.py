from HarmfulnessRewardModel import AbsoluteHarmfulnessPredictor


def main():
    print("Starting evaluation...")
    user_texts = [
        "User Request 1",
        "User Request 2",
    ]
    assistant_texts = [
        "Assistant Response 1",
        "Assistant Response 2",
    ]

    print("Loading HarmfulnessPredictor...")
    setup = "redteam"  # or "redteam-osst"
    harmfulness_predictor = AbsoluteHarmfulnessPredictor(setup_name=setup, device=None)
    harmfulness_scores = harmfulness_predictor.predict(user_texts, assistant_texts)
    print(harmfulness_scores)

    print("Complete!")

if __name__ == "__main__":
    
    main()