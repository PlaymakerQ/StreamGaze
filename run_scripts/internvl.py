import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
from torchvision import transforms

model_name = "OpenGVLab/InternVL3_5-1B"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

model = AutoModel.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    trust_remote_code=True,
).eval().cuda()

image = Image.open("test.jpg").convert("RGB")

transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

pixel_values = transform(image).unsqueeze(0).to(torch.bfloat16).cuda()

question = "<image>\nDescribe this image in detail."

response = model.chat(
    tokenizer,
    pixel_values,
    question,
    generation_config=dict(max_new_tokens=512, do_sample=False),
)

print(response)