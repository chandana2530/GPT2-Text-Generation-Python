# ======================================================
# TEXT GENERATION USING GPT-2
# Generate paragraphs based on user prompts
# ======================================================

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ------------------------------------------------------
# Load Pretrained GPT-2 Model
# ------------------------------------------------------

print("Loading GPT-2 model...")

model_name = "gpt2"

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

model.eval()

print("Model loaded successfully!\n")

# ------------------------------------------------------
# Text Generation Function
# ------------------------------------------------------

def generate_text(prompt, max_length=150):

    # Encode prompt
    inputs = tokenizer.encode(prompt, return_tensors="pt")

    # Generate output
    outputs = model.generate(
        inputs,
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return generated_text


# ------------------------------------------------------
# Example Prompts
# ------------------------------------------------------

example_topics = [
    "Artificial Intelligence is transforming the world because",
    "Climate change is a major global challenge because",
    "Machine learning helps businesses by",
    "The future of space exploration will depend on"
]

print("Example Generated Paragraphs\n")

for topic in example_topics:

    print("--------------------------------------------------")
    print("Prompt:", topic)
    print("--------------------------------------------------")

    generated = generate_text(topic)

    print(generated)
    print("\n")


# ------------------------------------------------------
# User Input Prompt
# ------------------------------------------------------

print("===============================================")
print("TEXT GENERATION USING GPT-2")
print("===============================================")

user_prompt = input("\nEnter a topic for text generation: ")

generated_paragraph = generate_text(user_prompt)

print("\nGenerated Paragraph:\n")
print("-----------------------------------------------")
print(generated_paragraph)
print("-----------------------------------------------")