N_GPUS=2
BATCH_SIZE=4
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets

OUTPUT_DIR=./outputs/def-detr-base/voc2water/voc2water_1120_2card_bs_4_new_data_8k/inpaint_da


CUDA_VISIBLE_DEVICES=7,8 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:28506 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 8 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712_6 \
--target_dataset inpaintda_voc2water_shift_1118 \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 40 \
--epoch_lr_drop 40 \
--epoch_mae_decay 10 \
--mode teaching \
--oracle 1 \
--teach_box_loss 1 \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/voc2water_0717_scratch/teaching/model_best.pth \


