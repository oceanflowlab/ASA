BATCH_SIZE=16
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city2bdd/evaluation

CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 torchrun \
--rdzv_endpoint localhost:26508 \
--nproc_per_node=1 \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset bdd100k \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city2bdd/teaching/model_best.pth \
