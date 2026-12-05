N_GPUS=1
BATCH_SIZE=4
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets
OUTPUT_DIR=./outputs/def-detr-base/voc2clip/eval

CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=2 torchrun \
--rdzv_endpoint localhost:26508 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset clipart \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/clean_code/daod/outputs/def-detr-base/voc2clip/all_scratch_50_2card_bs_4_new_data_1120_8k/inpaint/model_best.pth #40.7
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2clip/all_scratch_50_2_totalbs_4_retry/inpaint/model_best.pth ## 38.8
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2clip/all_scratch_50/inpaint/model_best.pth  ## 38.8
#--resume /network_space/server127/shared/zhaozijing/MRT/outputs/def-detr-base/voc2clip/inpaint_da/model_best.pth #39.9
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2clip/all_scratch_50_4/inpaint/model_best.pth  ## 40.7
# --resume /network_space/server127_2/shared/xz/InpaintDA/MRT/resumes/clipart/model_best.pth \


