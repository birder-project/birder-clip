---
tags:
- image-to-text
- birder
- birder-clip
- pytorch
library_name: birder-clip
license: apache-2.0
base_model:
- UCSC-VLAA/openvision2-vit-large-patch14-336-vision-only
---

# Model Card for openvision_v2_vit_l14

A ViT L/14 image captioning model from OpenVision 2 by Liu et al., converted to the Birder CLIP format for generating detailed image descriptions.

See: <https://huggingface.co/UCSC-VLAA/openvision2-vit-large-patch14-336-vision-only> and <https://github.com/UCSC-VLAA/OpenVision> for further details.

## Model Details

- **Model Type:** Image captioning model
- **Model Stats:**
    - Params (M): 438.5
    - Input image size: 336 x 336
    - Text context length: 128 tokens

- **Papers:**
    - An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale: <https://arxiv.org/abs/2010.11929>
    - OpenVision 2: A Family of Generative Pretrained Visual Encoders for Multimodal Learning: <https://arxiv.org/abs/2509.01644>

## Model Usage

### Image Captioning

```python
import torch
from PIL import Image

import birder_clip
from birder_clip.inference.caption import generate_captions

# Option 1: manual setup (more control over preprocessing)
net, model_info = birder_clip.load_pretrained_model("openvision_v2_vit_l14", inference=True)

# Get the image size the model was trained on
size = birder_clip.get_size_from_signature(model_info.signature)

# Create an inference transform
transform = birder_clip.inference_transform(size, model_info.rgb_stats)

# Option 2: helper (quick start with default preprocessing)
net, model_info, transform = birder_clip.load_pretrained_model_and_transform("openvision_v2_vit_l14", inference=True)

tokenizer = birder_clip.load_pretrained_tokenizer("openvision_v2_vit_l14")

image = Image.open("path/to/image.jpeg").convert("RGB")

with torch.inference_mode():
    captions = generate_captions(net, tokenizer, transform(image).unsqueeze(dim=0))
    # captions is a list of strings, one per image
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

@misc{liu2025openvision2familygenerative,
      title={OpenVision 2: A Family of Generative Pretrained Visual Encoders for Multimodal Learning},
      author={Yanqing Liu and Xianhang Li and Letian Zhang and Zirui Wang and Zeyu Zheng and Yuyin Zhou and Cihang Xie},
      year={2025},
      eprint={2509.01644},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.01644},
}
```
