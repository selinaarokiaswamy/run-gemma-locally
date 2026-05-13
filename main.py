

# Imports
import transformers, torch, os
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig


torch.cuda.empty_cache()

# Login to Hugging Face if using Hugging Face models
login(token=os.getenv("HF_TOKEN")) # Paste your token here


def initialize_and_load_model():

  # Model name
  model_id = "google/gemma-2-2b-it"

  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_compute_dtype=torch.float16
  )

  # Load tokenizer
  tokenizer = AutoTokenizer.from_pretrained(model_id)

  # Load model with quantization
  model = AutoModelForCausalLM.from_pretrained(
      model_id,
      device_map="auto",
      quantization_config=bnb_config
  )

  # Now create pipeline (no quantization_config here!)
  pipe = pipeline(
      "text-generation",
      model=model,
      tokenizer=tokenizer
  )

  return pipe

pipe = initialize_and_load_model()



# Generate
outputs = pipe(
    "Explain the theory of relativity to a 5-year-old.",
    max_new_tokens=100
)

print(outputs[0]["generated_text"])