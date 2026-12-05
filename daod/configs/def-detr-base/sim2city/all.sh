N_GPUS=2
BATCH_SIZE=4
DATA_ROOT=/network_space/server129/zhaozijing/datasets


OUTPUT_DIR=./outputs/def-detr-base/sim2city/all_retry/inpaint_pretrain
CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=4 torchrun \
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
--init_weights_dir /network_space/server127/shared/zhaozijing/MRT/ckpts \



OUTPUT_DIR=./outputs/def-detr-base/sim2city/all_retry/source_only

CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:26510 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 4 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset sim10k \
--target_dataset cityscapes_car_only \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 50 \
--epoch_lr_drop 40 \
--mode single_domain \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/sim2city/all_retry/inpaint_pretrain/model_best.pth \


OUTPUT_DIR=./outputs/def-detr-base/sim2city/all_retry/cross_domain_mae

CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:26510 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 4 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset sim10k \
--target_dataset cityscapes_car_only \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 40 \
--epoch_lr_drop 20 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/sim2city/all_retry/source_only/model_best.pth \


OUTPUT_DIR=./outputs/def-detr-base/sim2city/all_retry/teaching

CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:26510 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 4 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset sim10k \
--target_dataset cityscapes_car_only \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 40 \
--epoch_lr_drop 20 \
--mode teaching \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/sim2city/all_retry/cross_domain_mae/model_best.pth \
--epoch_retrain 10 \
--epoch_mae_decay 10 \
--threshold 0.3 \
--max_dt 0.5 \
--teach_box_loss 1


