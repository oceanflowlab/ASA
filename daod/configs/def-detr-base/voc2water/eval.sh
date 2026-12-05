N_GPUS=1
BATCH_SIZE=4
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets
OUTPUT_DIR=./outputs/def-detr-base/voc2water/eval

CUDA_VISIBLE_DEVICES=8 OMP_NUM_THREADS=2 torchrun \
--rdzv_endpoint localhost:26500 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 8 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712_6 \
--target_dataset watercolor \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/clean_code/daod/outputs/def-detr-base/voc2water/voc2water_1120_2card_bs_4_new_data_8k/inpaint_da/model_best.pth #47.0
# --resume /network_space/server127_2/shared/xz/InpaintDA/MRT/resumes/watercolor/model_best.pth #40.3
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2water_0717_scratch/teaching/model_best.pth #41.7
#--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2water_0717_scratch/inpaint_da/model_best.pth \
#--resume /network_space/server127/shared/zhaozijing/MRT/outputs/def-detr-base/voc2water/teaching/model_best.pth

