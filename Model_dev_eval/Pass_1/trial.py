import os
from dotenv import load_dotenv
import dspy

load_dotenv()
hf_key = os.environ["HUGGINGFACE_API_KEY"]

test_models = [
    "openai/meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "huggingface/meta-llama/Llama-3.2-3B-Instruct",
]

for m in test_models:
    print(f"\nTesting: {m}")
    try:
        lm = dspy.LM(
            model=m,
            model_type="chat",
            temperature=0.0,
            max_tokens=200,
            api_base="https://router.huggingface.co/v1",
            api_key=hf_key,
        )
        dspy.configure(lm=lm, cache=False)

        sig = dspy.Signature("text -> answer")
        pred = dspy.Predict(sig)
        out = pred(text="Say hello in five words.")
        print("SUCCESS")
        print(out)
    except Exception as e:
        print("FAILED")
        print(e)