# Changelog

## 0.1.1 - 2026-12-27

### Added

- **Pretrained text encoders** are now available in `train` with `--text-encoder-pretrained`. The flag loads the Hugging Face backbone and leaves the text projection randomly initialized.
- **Caption Decoding Options**: The `caption` script accepts `--min-new-tokens`, `--repetition-penalty` and `--seed`, and samples captions with `--temperature`, `--top-k` and `--top-p`.
- **MaMMUT Text Decoder Options**: The `dual_mode_decoder` config accepts `abs_pos_embed`, `rope` and `rope_temperature` for rotary positional embeddings, and `mlp_layer_type`, `attn_proj_bias` and `mlp_bias` for SwiGLU and bias-free layers.
- **CoCa Text Decoder Options**: The `conditioned_decoder` config accepts `mlp_layer_type`, `attn_proj_bias` and `mlp_bias` for SwiGLU and bias-free layers.
- **Visual Causal Decoder Options**: The `visual_causal_text_decoder` config accepts `rope` and `rope_temperature` for rotary positional embeddings, and `mlp_layer_type`, `attn_proj_bias` and `mlp_bias` for SwiGLU and bias-free layers.
- **Pretrained Models**:
    - `laion_clip_vit_l14`: Added [LAION](https://arxiv.org/abs/2210.08402) ViT-L/14 CLIP image-text model pretrained weights.
    - `laion_clip_vit_h14`: Added [LAION](https://arxiv.org/abs/2210.08402) ViT-H/14 CLIP image-text model pretrained weights.
    - `laion_clip_convnext_v1_base`: Added [LAION](https://arxiv.org/abs/2210.08402) ConvNeXt v1 Base CLIP image-text model pretrained weights.
    - `openvision_v2_vit_l14`: Added UCSC-VLAA [OpenVision 2](https://arxiv.org/abs/2509.01644) ViT-L/14 image captioning model pretrained weights.

### Changed

- **Visual Causal Decoder Positional Embedding Option (Breaking)**: Renamed the `pos_embedding` config option to `abs_pos_embed`, matching the text encoder and the MaMMUT decoder.

### Fixed

- **Frozen Positional Embeddings**: Adjusting the context length of a text encoder or decoder keeps a frozen learned positional embedding frozen.
- **OpenVision Caption Decoding**: The `openvision_v1` and `openvision_v2` tokenizers now remove the spaces WordPiece decoding leaves around punctuation and contractions. Previously, captions were decoded as `bird ' s` instead of `bird's`.

## 0.1.0 - 2026-12-26

### Added

- Initial beta release
