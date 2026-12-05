N_GPUS=2
BATCH_SIZE=4
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city_origin/inpaint_da_initial

# CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 torchrun \
# --rdzv_endpoint localhost:28507 \
# --nproc_per_node=${N_GPUS} \
# main.py \
# --backbone resnet50 \
# --num_encoder_layers 6 \
# --num_decoder_layers 6 \
# --num_classes 9 \
# --dropout 0.1 \
# --data_root ${DATA_ROOT} \
# --source_dataset cityscapes \
# --target_dataset inpaintda_city2foggy \
# --align_img_size 1 \
# --batch_size ${BATCH_SIZE} \
# --eval_batch_size ${BATCH_SIZE} \
# --lr 2e-4 \
# --lr_backbone 2e-5 \
# --lr_linear_proj 2e-5 \
# --epoch 50 \
# --epoch_lr_drop 40 \
# --epoch_retrain 10 \
# --mode teaching \
# --oracle 1 \
# --teach_box_loss 1 \
# --output_dir ${OUTPUT_DIR} \
CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 torchrun \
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
--target_dataset inpaintda_city2foggy \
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


#### then origina source_noly
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city_origin/inpaint_da_after_source_only

CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 torchrun \
--rdzv_endpoint localhost:26507 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset cityscapes \
--target_dataset foggy_cityscapes \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 50 \
--epoch_lr_drop 40 \
--mode single_domain \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city_origin/inpaint_da_initial/model_best.pth \



##### mae ######


DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city_origin/inpaint_da_after_source_only_after_mae

CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 torchrun \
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
--target_dataset foggy_cityscapes \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 40 \
--epoch_lr_drop 30 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city_origin/inpaint_da_after_source_only/model_best.pth \


##### teaching ######
DATA_ROOT=/network_space/server129/zhaozijing/datasets
OUTPUT_DIR=./outputs/def-detr-base/city_origin/inpaint_da_after_source_only_after_mae_teaching


CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 torchrun \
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
--target_dataset foggy_cityscapes \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${BATCH_SIZE} \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 80 \
--epoch_lr_drop 80 \
--mode teaching \
--output_dir ${OUTPUT_DIR} \
--resume /network_space/server127_2/shared/xz/InpaintDA/MRT/outputs/def-detr-base/city_origin/inpaint_da_after_source_only_after_mae/model_best.pth \
--epoch_retrain 40 \
--epoch_mae_decay 10 \
--threshold 0.3 \
--max_dt 0.45

