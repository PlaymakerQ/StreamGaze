"""Qwen3-VL model wrapper used by QA generation and filtering steps."""

import gc

import torch
from transformers import AutoProcessor


DEFAULT_QWEN_MODEL = "2B"


class Qwen3VLModel:
    """Owns Qwen3-VL model selection, loading, and text generation."""

    def __init__(self, model_name=DEFAULT_QWEN_MODEL):
        self.model_alias = model_name
        self.model_choices = self.build_model_choices()
        self.model_name = self.resolve_model_name(model_name)
        self.model = None
        self.processor = None

    def build_model_choices(self):
        return {
            "1B": "Qwen/Qwen3-VL-1B-Instruct",
            "2B": "Qwen/Qwen3-VL-2B-Instruct",
            "4B": "Qwen/Qwen3-VL-4B-Instruct",
            "8B": "Qwen/Qwen3-VL-8B-Instruct",
            "30B": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        }

    def resolve_model_name(self, model_name):
        """Resolve a size alias or pass through a full Hugging Face model name."""
        return self.model_choices.get(model_name, model_name)

    def alias_help(self):
        return ", ".join(self.model_choices.keys())

    def prepare(self):
        """Run lightweight setup and load the model once."""
        self.clear_accelerator_cache()
        self.print_selection()
        self.load()

    def clear_accelerator_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def print_selection(self):
        print(f"Qwen3-VL model selected: {self.model_alias} -> {self.model_name}")
        if torch.cuda.is_available():
            print(f"GPU memory before model loading: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    def print_gpu_details(self):
        if torch.cuda.is_available():
            print(f" GPU available: {torch.cuda.device_count()} devices")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"   Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
        else:
            print("[ERROR] No GPU available, using CPU")

    def get_model_class(self):
        """Choose the dense or MoE Qwen3-VL model class for the checkpoint."""
        if "A3B" in self.model_name:
            from transformers import Qwen3VLMoeForConditionalGeneration
            return Qwen3VLMoeForConditionalGeneration

        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration

    def load(self):
        if self.model is not None and self.processor is not None:
            return

        print(f"Loading Qwen3-VL model: {self.model_name}...")
        model_class = self.get_model_class()
        self.model = model_class.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        print("Qwen3-VL model loaded successfully!")
        self.print_gpu_details()

    def generate(self, prompt, max_tokens=500, temperature=0.3):
        response = self.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    @property
    def chat(self):
        self.load()

        class Chat:
            def __init__(self, model, processor):
                self.completions = Qwen3VLModel.ChatCompletions(model, processor)

        return Chat(self.model, self.processor)

    class ChatCompletions:
        def __init__(self, model, processor):
            self.model = model
            self.processor = processor

        def create(self, model=None, messages=None, temperature=0.3, max_tokens=300, **kwargs):
            """OpenAI-compatible interface for chat completions."""
            qwen_messages = []
            for msg in messages or []:
                if isinstance(msg, dict):
                    role = msg.get('role', 'user')
                    content = msg.get('content', '')
                    qwen_messages.append({
                        'role': role,
                        'content': [{'type': 'text', 'text': content}],
                    })

            inputs = self.processor.apply_chat_template(
                qwen_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.inference_mode():
                generated_ids = self.model.generate(**inputs, max_new_tokens=max_tokens)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            class Choice:
                def __init__(self, text):
                    self.message = type('Message', (), {'content': text})()

            class Response:
                def __init__(self, text):
                    self.choices = [Choice(text)]

            return Response(output_text[0] if output_text else "")
