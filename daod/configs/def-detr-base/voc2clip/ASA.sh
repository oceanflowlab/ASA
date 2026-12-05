N_GPUS=2
BATCH_SIZE=4
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets
OUTPUT_DIR=./outputs/def-detr-base/voc2clip/all_scratch_50_2card_bs_4_new_data_1120_8k/inpaint

CUDA_VISIBLE_DEVICES=2,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:28519 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset inpaintda_voc2clip_shift_1118 \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 40 \
--epoch_lr_drop 30 \
--epoch_retrain 20 \
--mode teaching \
--oracle 1 \
--teach_box_loss 1 \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/resumes/clipart/model_best.pth \

