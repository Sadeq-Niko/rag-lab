from transformers import pipeline

class HFGenerator:
    def __init__(self, model_name="google/flan-t5-base"):
        self.pipe = pipeline("text2text-generation", model=model_name)

    def generate(self, query, context):
        prompt = f"Answer based on the context:\n\n{context}\n\nQuestion: {query}\nAnswer:"
        return self.pipe(prompt, max_length=256)[0]["generated_text"]
