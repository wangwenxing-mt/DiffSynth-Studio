export MUSA_VISIBLE_DEVICES="7"
accelerate launch --num_processes 1 examples/wanvideo/model_training/train.py \
  --dataset_base_path data/example_video_dataset \
  --dataset_metadata_path data/example_video_dataset/metadata_vace.csv \
  --data_file_keys "video,vace_video,vace_reference_image" \
  --height 480 \
  --width 832 \
  --num_frames 17 \
  --dataset_repeat 100 \
  --model_paths '[
      [
          "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00001-of-00007.safetensors",
	      "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00002-of-00007.safetensors",
	      "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00003-of-00007.safetensors",
	      "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00004-of-00007.safetensors",
	      "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00005-of-00007.safetensors",
	      "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00006-of-00007.safetensors",
          "/data/model/Wan2.1-VACE-14B/diffusion_pytorch_model-00007-of-00007.safetensors"
      ],
      "/data/model/Wan2.1-VACE-14B/models_t5_umt5-xxl-enc-bf16.pth",
      "/data/model/Wan2.1-VACE-14B/Wan2.1_VAE.pth"
  ]' \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.vace." \
  --output_path "./models/train/Wan2.1-VACE-14B_lora" \
  --lora_base_model "vace" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "vace_video,vace_reference_image" \
  --use_gradient_checkpointing_offload
