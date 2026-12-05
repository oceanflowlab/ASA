N_GPUS=2
BATCH_SIZE=4
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/sim2city/inpaint_direct_from_ckpt
CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:28510 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 4 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset sim10k \
--target_dataset inpaintda_sim2city \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 50 \
--epoch_lr_drop 40 \
--epoch_mae_decay 10 \
--mode teaching \
--oracle 1 \
--teach_box_loss 1 \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127/shared/zhaozijing/MRT/outputs/def-detr-base/sim2city/teaching/model_best.pth \
