N_GPUS=4
BATCH_SIZE=8
DATA_ROOT=/network_space/storage43/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/voc2clip/all_scratch_50_4/source_only

CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26518 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset clipart \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 20 \
--epoch_lr_drop 18 \
--init_weights_dir /network_space/server127/shared/zhaozijing/MRT/ckpts \
--mode single_domain \
--output_dir ${OUTPUT_DIR}


OUTPUT_DIR=./outputs/def-detr-base/voc2clip/all_scratch_50_4/cross_domain_mae

CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26518 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset clipart \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 20 \
--epoch_lr_drop 15 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/voc2clip/all_scratch_50_4/source_only/model_best.pth \


OUTPUT_DIR=./outputs/def-detr-base/voc2clip/all_scratch_50_4/teaching

CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26518 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset clipart \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 40 \
--epoch_lr_drop 20 \
--mode teaching \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/voc2clip/all_scratch_50_4/cross_domain_mae/model_best.pth \
--epoch_retrain 40 \
--epoch_mae_decay 10 \
--threshold 0.3 \
--alpha_dt 0.45 \
--max_dt 0.42

OUTPUT_DIR=./outputs/def-detr-base/voc2clip/all_scratch_50_4/inpaint

CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:28518 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 22 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712 \
--target_dataset inpaintda_voc2clip \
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
--resume ./outputs/def-detr-base/voc2clip/all_scratch_50_4/cross_domain_mae/model_best.pth \

