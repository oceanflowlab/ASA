N_GPUS=4
BATCH_SIZE=8
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets
OUTPUT_DIR=./outputs/def-detr-base/voc2water_0717_scratch/source_only

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26500 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 8 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712_6 \
--target_dataset watercolor \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 30 \
--epoch_lr_drop 20 \
--mode single_domain \
--init_weights_dir /network_space/server127/shared/zhaozijing/MRT/ckpts \
--output_dir ${OUTPUT_DIR}


OUTPUT_DIR=./outputs/def-detr-base/voc2water_0717_scratch/cross_domain_mae

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26501 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 8 \
--align_img_size 1 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712_6 \
--target_dataset watercolor \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 15 \
--epoch_lr_drop 10 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/voc2water_0717_scratch/source_only/model_best.pth \


OUTPUT_DIR=./outputs/def-detr-base/voc2water_0717_scratch/teaching

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26502 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 8 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset VOC0712_6 \
--target_dataset watercolor \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 5e-5 \
--lr_backbone 5e-6 \
--lr_linear_proj 5e-6 \
--epoch 30 \
--epoch_lr_drop 31 \
--mode teaching \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/voc2water_0717_scratch/cross_domain_mae/model_best.pth \
--epoch_retrain 10 \
--epoch_mae_decay 10 \
--threshold 0.3 \
--alpha_dt 0.45 \
--max_dt 0.42


OUTPUT_DIR=./outputs/def-detr-base/voc2water_0717_scratch/inpaint_da


CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=8 torchrun \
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
--target_dataset inpaintda_sd3_voc2water_shifted \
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
--resume ./outputs/def-detr-base/voc2water_0717_scratch/teaching/model_best.pth \


