---
tags:
- zero-shot-image-classification
- birder
- birder-clip
- pytorch
library_name: birder-clip
license: apache-2.0
base_model:
- facebook/PE-Core-B16-224
---

# Model Card for pe_core_b16

A RoPEi ViT B/16 image-text model from PE-Core by Bolya et al., converted to the Birder CLIP format for zero-shot image classification and image-text retrieval.
This version preserves the original model weights and architecture, including the image encoder with attention pooling, the text encoder and their projection layers.

See: <https://huggingface.co/facebook/PE-Core-B16-224> and <https://github.com/facebookresearch/perception_models> for further details.

## Model Details

- **Model Type:** CLIP image-text dual encoder
- **Model Stats:**
    - Params (M): 447.7
    - Input image size: 224 x 224
    - Text context length: 32 tokens
    - Embedding size: 1024

- **Papers:**
    - An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale: <https://arxiv.org/abs/2010.11929>
    - Rotary Position Embedding for Vision Transformer: <https://arxiv.org/abs/2403.13298>
    - Perception Encoder: The best visual embeddings are not at the output of the network: <https://arxiv.org/abs/2504.13181>

## Model Usage

### Zero-Shot Image Classification

```python
import torch
from PIL import Image

import birder_clip

# Option 1: manual setup (more control over preprocessing)
net, model_info = birder_clip.load_pretrained_model("pe_core_b16", inference=True)

# Get the image size the model was trained on
size = birder_clip.get_size_from_signature(model_info.signature)

# Create an inference transform
transform = birder_clip.inference_transform(size, model_info.rgb_stats)

# Option 2: helper (quick start with default preprocessing)
net, model_info, transform = birder_clip.load_pretrained_model_and_transform("pe_core_b16", inference=True)

tokenizer = birder_clip.load_pretrained_tokenizer("pe_core_b16")

image = Image.open("path/to/image.jpeg").convert("RGB")
class_names = ["European robin", "red fox", "monarch butterfly"]
tokens = tokenizer([f"a photo of a {class_name}" for class_name in class_names])

with torch.inference_mode():
    logits = net(transform(image).unsqueeze(dim=0), tokens)
    probabilities = logits.softmax(dim=-1)
    # probabilities is a torch.Tensor with torch.Size([1, 3]), representing class probabilities in class_names order
```

### Image and Text Embeddings

```python
import torch
from PIL import Image

import birder_clip

# Option 1: manual setup (more control over preprocessing)
net, model_info = birder_clip.load_pretrained_model("pe_core_b16", inference=True)

# Get the image size the model was trained on
size = birder_clip.get_size_from_signature(model_info.signature)

# Create an inference transform
transform = birder_clip.inference_transform(size, model_info.rgb_stats)

# Option 2: helper (quick start with default preprocessing)
net, model_info, transform = birder_clip.load_pretrained_model_and_transform("pe_core_b16", inference=True)

tokenizer = birder_clip.load_pretrained_tokenizer("pe_core_b16")

image = Image.open("path/to/image.jpeg").convert("RGB")
tokens = tokenizer(["a European robin perched on a branch", "a red fox in a meadow"])

with torch.inference_mode():
    image_embeddings = net.encode_image(transform(image).unsqueeze(dim=0), normalize=True)
    text_embeddings = net.encode_text(tokens, normalize=True)
    # image_embeddings and text_embeddings have torch.Size([1, 1024]) and torch.Size([2, 1024]), respectively

    # Calculate cosine similarity (higher = more similar, range: -1 to 1)
    similarity = image_embeddings @ text_embeddings.T
```

## Citation

```bibtex
@misc{dosovitskiy2021imageworth16x16words,
      title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
      author={Alexey Dosovitskiy and Lucas Beyer and Alexander Kolesnikov and Dirk Weissenborn and Xiaohua Zhai and Thomas Unterthiner and Mostafa Dehghani and Matthias Minderer and Georg Heigold and Sylvain Gelly and Jakob Uszkoreit and Neil Houlsby},
      year={2021},
      eprint={2010.11929},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2010.11929},
}

@misc{heo2024rotarypositionembeddingvision,
      title={Rotary Position Embedding for Vision Transformer},
      author={Byeongho Heo and Song Park and Dongyoon Han and Sangdoo Yun},
      year={2024},
      eprint={2403.13298},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2403.13298},
}

@misc{bolya2025perceptionencoderbestvisual,
      title={Perception Encoder: The best visual embeddings are not at the output of the network},
      author={Daniel Bolya and Po-Yao Huang and Peize Sun and Jang Hyun Cho and Andrea Madotto and Chen Wei and Tengyu Ma and Jiale Zhi and Jathushan Rajasegaran and Hanoona Rasheed and Junke Wang and Marco Monteiro and Hu Xu and Shiyu Dong and Nikhila Ravi and Daniel Li and Piotr Dollár and Christoph Feichtenhofer},
      year={2025},
      eprint={2504.13181},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2504.13181},
}
```
