# Reference Training Procedure

## Network Specific Training Procedures

- [CLIP](#clip)
- [SigLIP](#siglip)
- [CoCa](#coca)
- [MaMMUT](#mammut)
- [OpenVision v2](#openvision-v2)
- [LiT](#lit)

### CLIP

#### CLIP: ViT b16, text transformer, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network clip --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --loss clip --batch-size 384 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-color-jitter-prob 0.6 --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

With gradient checkpointing

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network clip --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --loss clip --batch-size 512 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-color-jitter-prob 0.6 --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --grad-checkpointing --compile --data-path data/training.csv
```

With gradient accumulation

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network clip --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --loss clip --batch-size 384 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --grad-accum-steps 16 --grad-accum-cache-negatives --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-color-jitter-prob 0.6 --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

#### CLIP: ViT VMoE vS/32 8E 2K Last2S2, text transformer, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network clip --image-encoder vit_vmoe_vs32_8e_2k_last2s2 --text-encoder transformer_encoder --embed-dim 512 --loss clip --moe-training --batch-size 256 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 224 --context-length 32 --aug-type clip --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

### SigLIP

#### SigLIP: ViT b16, text transformer, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network siglip --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --loss siglip --batch-size 384 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.95 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-color-jitter-prob 0.6 --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

With gradient accumulation

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network siglip --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --loss siglip --batch-size 384 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.95 --grad-accum-steps 16 --grad-accum-cache-negatives --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-color-jitter-prob 0.6 --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

### CoCa

#### CoCa: ViT b16, text transformer, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network coca --image-encoder vit_b16 --text-encoder transformer_encoder --embed-dim 512 --text-encoder-config '{"pad_token_id": 0}' --loss coca --coca-caption-loss-weight 2.0 --batch-size 256 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 192 --context-length 32 --aug-type clip --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

CoCa requires the text encoder `pad_token_id` to be set, which enables padding masking. By default, padding is located by the first EOS (`text_mask_mode="eos"`), so the text encoder `eos_token_id` must match the tokenizer. It defaults to `49407`, the `simple_tokenizer` EOS id.

For caption-only fine-tuning from a pretrained CoCa checkpoint, disable the contrastive loss and use a lower learning rate, e.g. `--coca-contrastive-loss-weight 0.0 --lr 1e-5`.

### MaMMUT

#### MaMMUT: ViT b32, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network mammut --image-encoder vit_b32_pn_npn --embed-dim 512 --loss coca --coca-caption-loss-weight 2.0 --caption-z-loss-weight 1e-5 --batch-size 512 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.003 --wd 0.25 --norm-wd 0.0 --bias-weight-decay 0.0 --lr-scheduler-update step --lr-scheduler cosine --lr-cosine-min 0.0 --epochs 32 --warmup-steps 10000 --size 224 --context-length 77 --aug-type clip --resize-min-scale 0.9 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --wds --wds-info https://huggingface.co/datasets/pixparse/cc12m-wds/resolve/main/_info.json --wds-training-split train
```

#### MaMMUT: ViT b16, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network mammut --image-encoder vit_b16 --embed-dim 512 --loss coca --batch-size 256 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --grad-accum-steps 8 --lr 0.001 --wd 0.01 --lr-scheduler polynomial --epochs 200 --warmup-epochs 4 --size 224 --context-length 64 --aug-type clip --resize-min-scale 0.68 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

### OpenVision v2

#### OpenVision v2: ViT l14

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network openvision_v2 --image-encoder vit_l14 --loss caption --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 8 --lr 0.001 --wd 0.2 --lr-scheduler cosine --lr-cosine-min 0.0 --epochs 800 --warmup-epochs 5 --size 112 --context-length 128 --aug-type clip --clip-gray-prob 0.2 --rgb-mode clip --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

For the 224px fine-tune stage, switch to `--lr 2.5e-5` for about 15% of the total training length.

#### OpenVision v2: RoPE SoViT reg8 150m p14 swiglu rms AVG (frozen image encoder)

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network openvision_v2 --image-encoder rope_vit_reg8_so150m_p14_swiglu_rms_avg --image-encoder-pretrained models/rope_vit_reg8_so150m_p14_swiglu_rms_avg_capi.pt --loss caption --freeze-image-encoder --batch-size 256 --opt adamw --opt-fused --opt-betas 0.9 0.95 --grad-accum-steps 8 --lr 0.001 --wd 0.2 --lr-scheduler cosine --lr-cosine-min 0.0 --epochs 200 --warmup-epochs 5 --size 224 --context-length 128 --aug-type clip --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```

### LiT

#### LiT: Bio-DINO, text transformer, d512

```sh
torchrun --nproc_per_node=2 -m birder_clip.scripts.train --network clip --tag lit --image-encoder vit_reg4_so150m_p14_ls --image-encoder-pretrained models/vit_reg4_so150m_p14_ls_dino-v2-bio-224px --text-encoder transformer_encoder --embed-dim 512 --loss clip --freeze-image-encoder --batch-size 384 --opt adamw --opt-fused --opt-eps 1e-6 --opt-betas 0.9 0.98 --lr 0.001 --lr-scheduler cosine --epochs 200 --warmup-epochs 5 --size 224 --context-length 48 --aug-type clip --rgb-mode centered --amp --amp-dtype bfloat16 --compile --data-path data/training.csv
```
