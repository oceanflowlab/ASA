N_GPUS=4
BATCH_SIZE=8
DATA_ROOT=/network_space/server127_2/shared/xz/InpaintDA/my_datasets

OUTPUT_DIR=./outputs/def-detr-base/city2bdd/inpaint_pretrain

CUDA_VISIBLE_DEVICES=3,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:28507 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset inpaintda_city2bdd \
--align_img_size 1 \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--init_weights_dir /network_space/server127/shared/zhaozijing/MRT/ckpts \
--epoch 50 \
--epoch_lr_drop 40 \
--mode single_domain \
--output_dir ${OUTPUT_DIR} \

OUTPUT_DIR=./outputs/def-detr-base/city2bdd/source_only
CUDA_VISIBLE_DEVICES=3,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26506 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset bdd100k \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 80 \
--resume ./outputs/def-detr-base/city2bdd/inpaint_pretrain/model_best.pth \
--epoch_lr_drop 60 \
--mode single_domain \
--output_dir ${OUTPUT_DIR}

OUTPUT_DIR=./outputs/def-detr-base/city2bdd/cross_domain_mae

CUDA_VISIBLE_DEVICES=3,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26507 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset bdd100k \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-5 \
--lr_backbone 2e-6 \
--lr_linear_proj 2e-6 \
--epoch 20 \
--epoch_lr_drop 20 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/city2bdd/source_only/model_best.pth \

OUTPUT_DIR=./outputs/def-detr-base/city2bdd/teaching

CUDA_VISIBLE_DEVICES=3,5,6,7 OMP_NUM_THREADS=8 torchrun \
--rdzv_endpoint localhost:26508 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset bdd100k \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-5 \
--lr_backbone 2e-6 \
--lr_linear_proj 2e-6 \
--epoch 20 \
--epoch_lr_drop 20 \
--mode teaching \
--output_dir ${OUTPUT_DIR} \
--resume ./outputs/def-detr-base/city2bdd/cross_domain_mae/model_best.pth \
--epoch_retrain 10 \
--epoch_mae_decay 5 \
--alpha_dt 0.9 \
--max_dt 0.6 \
--teach_box_loss 1

