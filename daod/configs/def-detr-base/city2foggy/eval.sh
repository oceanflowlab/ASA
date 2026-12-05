BATCH_SIZE=8
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city2foggy/evaluation

CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=2 torchrun \
--rdzv_endpoint localhost:26508 \
--nproc_per_node=1 \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset foggy_cityscapes \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/clean_code/daod/outputs/def-detr-base/city_origin_retry_2card_bs_4/inpaint_da_after_source_only_after_mae_teaching/model_best.pth # 52.9
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city_origin_retry_2card_bs_2/inpaint_da_after_source_only_after_mae_teaching/model_best.pth
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city_origin/inpaint_da_after_source_only_after_mae_teaching/model_best.pth \
