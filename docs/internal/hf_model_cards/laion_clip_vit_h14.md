---
tags:
- zero-shot-image-classification
- birder
- birder-clip
- pytorch
library_name: birder-clip
license: mit
base_model:
- laion/CLIP-ViT-H-14-laion2B-s32B-b79K
---

# Model Card for laion_clip_vit_h14

A ViT H/14 image-text model trained by LAION using OpenCLIP on LAION-2B (the English subset of LAION-5B), converted to the Birder CLIP format for zero-shot image classification and image-text retrieval.

See: <https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K> and <https://github.com/mlfoundations/open_clip> for further details.

## Model Details

- **Model Type:** CLIP image-text dual encoder
- **Model Stats:**
    - Params (M): 986.1
    - Input image size: 224 x 224
    - Text context length: 77 tokens
    - Embedding size: 1024

- **Papers:**
    - An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale: <https://arxiv.org/abs/2010.11929>
    - Learning Transferable Visual Models From Natural Language Supervision: <https://arxiv.org/abs/2103.00020>
    - LAION-5B: An open large-scale dataset for training next generation image-text models: <https://arxiv.org/abs/2210.08402>

## Model Usage

### Zero-Shot Image Classification

```python
import torch
from PIL import Image

import birder_clip

# Option 1: manual setup (more control over preprocessing)
net, model_info = birder_clip.load_pretrained_model("laion_clip_vit_h14", inference=True)

# Get the image size the model was trained on
size = birder_clip.get_size_from_signature(model_info.signature)

# Create an inference transform
transform = birder_clip.inference_transform(size, model_info.rgb_stats)

# Option 2: helper (quick start with default preprocessing)
net, model_info, transform = birder_clip.load_pretrained_model_and_transform("laion_clip_vit_h14", inference=True)

tokenizer = birder_clip.load_pretrained_tokenizer("laion_clip_vit_h14")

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
net, model_info = birder_clip.load_pretrained_model("laion_clip_vit_h14", inference=True)

# Get the image size the model was trained on
size = birder_clip.get_size_from_signature(model_info.signature)

# Create an inference transform
transform = birder_clip.inference_transform(size, model_info.rgb_stats)

# Option 2: helper (quick start with default preprocessing)
net, model_info, transform = birder_clip.load_pretrained_model_and_transform("laion_clip_vit_h14", inference=True)

tokenizer = birder_clip.load_pretrained_tokenizer("laion_clip_vit_h14")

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

@misc{radford2021learningtransferablevisualmodels,
      title={Learning Transferable Visual Models From Natural Language Supervision},
      author={Alec Radford and Jong Wook Kim and Chris Hallacy and Aditya Ramesh and Gabriel Goh and Sandhini Agarwal and Girish Sastry and Amanda Askell and Pamela Mishkin and Jack Clark and Gretchen Krueger and Ilya Sutskever},
      year={2021},
      eprint={2103.00020},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2103.00020},
}

@misc{schuhmann2022laion5bopenlargescaledataset,
      title={LAION-5B: An open large-scale dataset for training next generation image-text models},
      author={Christoph Schuhmann and Romain Beaumont and Richard Vencu and Cade Gordon and Ross Wightman and Mehdi Cherti and Theo Coombes and Aarush Katta and Clayton Mullis and Mitchell Wortsman and Patrick Schramowski and Srivatsa Kundurthy and Katherine Crowson and Ludwig Schmidt and Robert Kaczmarczyk and Jenia Jitsev},
      year={2022},
      eprint={2210.08402},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2210.08402},
}
```
