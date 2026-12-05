BATCH_SIZE=16
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/sim2city/evaluation

CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 torchrun \
--rdzv_endpoint localhost:26510 \
--nproc_per_node=1 \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 4 \
--data_root ${DATA_ROOT} \
--source_dataset sim10k \
--target_dataset cityscapes_car_only \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/sim2city/all_retry_new/teaching/model_best.pth #64.1
# --resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/sim2city/all/teaching/model_best.pth

