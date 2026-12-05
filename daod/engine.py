import time
import datetime
import json
import torch
from torch.utils.data import DataLoader
from torch.distributed import all_reduce

from datasets.coco_style_dataset import DataPreFetcher
from datasets.coco_eval import CocoEvaluator

from models.criterion import post_process, get_pseudo_labels
from utils.distributed_utils import is_main_process
from utils.box_utils import box_cxcywh_to_xyxy, convert_to_xywh
from collections import defaultdict
from typing import List


def fetch_data(source_fetcher, target_fetcher):
    source_images, source_masks, source_annotations = source_fetcher.next()
    target_images, target_masks, target_annotations = target_fetcher.next()
    return source_images, source_masks, source_annotations, target_images, target_masks, target_annotations


def clip_gradients(model: torch.nn.Module, clip_max_norm: float = 0.0):
    if clip_max_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)


def record_loss(loss_dict: dict, epoch_loss_dict: dict):
    for k, v in loss_dict.items():
        epoch_loss_dict[k] += v.float().item()


def set_status(models: List[torch.nn.Module], status: str):
    for model in models:
        model.train() if status == 'train' else model.eval()


def train_one_epoch_standard(model: torch.nn.Module,
                             criterion: torch.nn.Module,
                             data_loader: DataLoader,
                             optimizer: torch.optim.Optimizer,
                             device: torch.device,
                             epoch: int,
                             clip_max_norm: float = 0.0,
                             print_freq: int = 20,
                             flush: bool = True):
    start_time = time.time()
    set_status([model, criterion], 'train')
    fetcher = DataPreFetcher(data_loader, device=device)
    images, masks, annotations = fetcher.next()
    # Training statistics
    epoch_loss, epoch_loss_dict = 0.0, defaultdict(float)
    for i in range(len(data_loader)):
        # Forward
        out = model(images, masks)
        # Loss
        loss, loss_dict = criterion(out, annotations)
        # Backward
        optimizer.zero_grad()
        loss.backward()
        clip_gradients(model, clip_max_norm)
        optimizer.step()
        # Record loss
        epoch_loss += loss.float().item()
        record_loss(loss_dict, epoch_loss_dict)
        # Data pre-fetch
        images, masks, annotations = fetcher.next()
        # Log
        if is_main_process() and (i + 1) % print_freq == 0:
            print('Training epoch ' + str(epoch) + ' : [ ' + str(i + 1) + '/' + str(len(data_loader)) + ' ] ' +
                  'total loss: ' + str(loss.float().item()), flush=flush)
    # Final process of training statistic
    epoch_loss /= len(data_loader)
    for k, v in epoch_loss_dict.items():
        epoch_loss_dict[k] /= len(data_loader)
    end_time = time.time()
    total_time_str = str(datetime.timedelta(seconds=int(end_time - start_time)))
    print('Training epoch ' + str(epoch) + ' finished. Time cost: ' + total_time_str +
          ' Epoch loss: ' + str(epoch_loss), flush=flush)
    return epoch_loss, epoch_loss_dict


def train_one_epoch_with_mae(model: torch.nn.Module,
                             criterion: torch.nn.Module,
                             criterion_mae: torch.nn.Module,
                             source_loader: DataLoader,
                             target_loader: DataLoader,
                             coef_target: float,
                             mask_ratio: float,
                             optimizer: torch.optim.Optimizer,
                             device: torch.device,
                             epoch: int,
                             clip_max_norm: float = 0.0,
                             print_freq: int = 20,
                             flush: bool = True):
    start_time = time.time()
    set_status([model, criterion, criterion_mae], 'train')
    source_fetcher = DataPreFetcher(source_loader, device=device)
    target_fetcher = DataPreFetcher(target_loader, device=device)
    # Training statistics
    epoch_loss, epoch_loss_dict = 0.0, defaultdict(float)
    total_iters = min(len(source_loader), len(target_loader))
    for i in range(total_iters):
        # Fetch data
        source_images, source_masks, source_annotations, target_images, target_masks, target_annotations = \
            fetch_data(source_fetcher, target_fetcher)
        # Source forward
        out = model(source_images, source_masks)
        # Target forward
        out_mae = model(target_images, target_masks, enable_mae=True, mask_ratio=mask_ratio)
        # Loss
        loss, loss_dict = criterion(out, source_annotations)
        loss_mae, loss_dict_mae = criterion_mae(out_mae, enable_mae=True)
        loss += loss_mae * coef_target
        loss_dict['loss_mae'] = loss_dict_mae['loss_mae']
        # Backward
        optimizer.zero_grad()
        loss.backward()
        clip_gradients(model, clip_max_norm)
        optimizer.step()
        # Record loss
        epoch_loss += loss.float().item()
        record_loss(loss_dict, epoch_loss_dict)
        # Log
        if is_main_process() and (i + 1) % print_freq == 0:
            print('Cross-domain MAE training epoch ' + str(epoch) + ' : [ ' + str(i + 1) + '/' +
                  str(total_iters) + ' ] ' + 'total loss: ' + str(loss.float().item()), flush=flush)
    # Final process of training statistic
    epoch_loss /= total_iters
    for k, v in epoch_loss_dict.items():
        epoch_loss_dict[k] /= total_iters
    end_time = time.time()
    total_time_str = str(datetime.timedelta(seconds=int(end_time - start_time)))
    print('Cross-domain MAE training epoch ' + str(epoch) + ' finished. Time cost: ' + total_time_str +
          ' Epoch loss: ' + str(epoch_loss), flush=flush)
    return epoch_loss, epoch_loss_dict


def train_one_epoch_teaching(student_model: torch.nn.Module,
                             teacher_model: torch.nn.Module,
                             criterion: torch.nn.Module,
                             criterion_pseudo: torch.nn.Module,
                             source_loader: DataLoader,
                             target_loader: DataLoader,
                             optimizer: torch.optim.Optimizer,
                             thresholds: List[float],
                             coef_target: float,
                             mask_ratio: float,
                             alpha_ema: float,
                             device: torch.device,
                             epoch: int,
                             oracle: bool = False,
                             enable_ema: bool = True,
                             enable_mae: bool = False,
                             clip_max_norm: float = 0.0,
                             print_freq: int = 20,
                             flush: bool = True):
    start_time = time.time()
    set_status([student_model, teacher_model, criterion, criterion_pseudo], 'train')
    source_fetcher = DataPreFetcher(source_loader, device=device)
    target_fetcher = DataPreFetcher(target_loader, device=device)
    # Record epoch losses
    epoch_loss = 0.0
    # Training data statistics
    epoch_source_loss_dict = defaultdict(float)
    epoch_target_loss_dict = defaultdict(float)
    total_iters = min(len(source_loader), len(target_loader))
    gt_box_num = [torch.zeros(1, dtype=torch.int, device=device) for _ in range(len(thresholds))]
    pseudo_box_num = [torch.zeros(1, dtype=torch.int, device=device) for _ in range(len(thresholds))]
    for i in range(total_iters):
        # Fetch data
        source_images, source_masks, source_annotations, target_images, target_masks, target_annotations = \
            fetch_data(source_fetcher, target_fetcher)
        target_teacher_images, target_student_images = target_images[0], target_images[1]
        # Source forward
        source_out = student_model(source_images, source_masks)
        source_loss, source_loss_dict = criterion(source_out, source_annotations, domain_label=0)
        # Target teacher forward
        with torch.no_grad():
            if not oracle:
                tch_out = teacher_model(target_teacher_images, target_masks)
                pseudo_labels = get_pseudo_labels(tch_out['logits_all'][-1], tch_out['boxes_all'][-1], thresholds)
                # Record pseudo box number
                for pseudo_label in pseudo_labels:
                    for c in pseudo_label['labels']:
                        pseudo_box_num[c.item()] += 1
            else:
                pseudo_labels = target_annotations
            for gt_label in target_annotations:
                for c in gt_label['labels']:
                    gt_box_num[c.item()] += 1
        # Target student forward
        target_student_out = student_model(target_student_images, target_masks, enable_mae, mask_ratio)
        target_loss, target_loss_dict = criterion_pseudo(target_student_out, pseudo_labels, 1, enable_mae)
        # Backward
        optimizer.zero_grad()
        loss = source_loss + coef_target * target_loss
        loss.backward()
        clip_gradients(student_model, clip_max_norm)
        optimizer.step()
        # Record epoch losses
        epoch_loss += loss.float().item()
        # update loss_dict
        record_loss(source_loss_dict, epoch_source_loss_dict)
        record_loss(target_loss_dict, epoch_target_loss_dict)
        # EMA update teacher
        if enable_ema:
            with torch.no_grad():
                state_dict, student_state_dict = teacher_model.state_dict(), student_model.state_dict()
                for key, value in state_dict.items():
                    state_dict[key] = alpha_ema * value + (1 - alpha_ema) * student_state_dict[key].detach()
                teacher_model.load_state_dict(state_dict)
        # Log
        if is_main_process() and (i + 1) % print_freq == 0:
            print('Teaching epoch ' + str(epoch) + ' : [ ' + str(i + 1) + '/' + str(total_iters) + ' ] ' +
                  'total loss: ' + str(loss.float().item()), flush=flush)
    # Final process of loss dict
    epoch_loss /= total_iters
    for k, v in epoch_source_loss_dict.items():
        epoch_source_loss_dict[k] /= total_iters
    for k, v in epoch_target_loss_dict.items():
        epoch_target_loss_dict[k] /= total_iters
    end_time = time.time()
    total_time_str = str(datetime.timedelta(seconds=int(end_time - start_time)))
    print('Teaching epoch ' + str(epoch) + ' finished. Time cost: ' + total_time_str +
          ' Epoch loss: ' + str(epoch_loss), flush=flush)
    # Log box number
    if not oracle:
        for n in pseudo_box_num:
            all_reduce(n)
        print('Pseudo box number: ' + str([n.item() for n in pseudo_box_num]), flush=flush)
    for n in gt_box_num:
        all_reduce(n)
    print('GT box number: ' + str([n.item() for n in gt_box_num]), flush=flush)
    return epoch_loss, epoch_source_loss_dict, epoch_target_loss_dict


@torch.no_grad()
def evaluate(model: torch.nn.Module,
             criterion: torch.nn.Module,
             data_loader_val: DataLoader,
             device: torch.device,
             print_freq: int,
             flush: bool = False):
    start_time = time.time()
    set_status([model, criterion], 'eval')
    if hasattr(data_loader_val.dataset, 'coco'):
        evaluator = CocoEvaluator(data_loader_val.dataset.coco)
    else:
        raise ValueError('Unsupported dataset type.')
    epoch_loss = 0.0
    for i, (images, masks, annotations) in enumerate(data_loader_val):
        # To CUDA
        images = images.to(device)
        masks = masks.to(device)
        annotations = [{k: v.to(device) for k, v in t.items()} for t in annotations]
        # Forward
        out = model(images, masks)
        logits_all, boxes_all = out['logits_all'], out['boxes_all']
        # Loss
        loss, loss_dict = criterion(out, annotations)
        epoch_loss += loss.float().item()
        if is_main_process() and (i + 1) % print_freq == 0:
            print('Evaluation : [ ' + str(i + 1) + '/' + str(len(data_loader_val)) + ' ] ' +
                  'total loss: ' + str(loss.float().item()), flush=flush)
        # mAP
        orig_image_sizes = torch.stack([anno['orig_size'] for anno in annotations], dim=0)
        results = post_process(logits_all[-1], boxes_all[-1], orig_image_sizes, 100)
        results = {anno['image_id'].item(): res for anno, res in zip(annotations, results)}
        evaluator.update(results)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    aps = evaluator.summarize()
    epoch_loss /= len(data_loader_val)
    end_time = time.time()
    total_time_str = str(datetime.timedelta(seconds=int(end_time - start_time)))
    print('Evaluation finished. Time cost: ' + total_time_str, flush=flush)
    return aps, epoch_loss / len(data_loader_val)


@torch.no_grad()
def export(model: torch.nn.Module,
           data_loader: DataLoader,
           thresholds: List[float],
           device: torch.device,
           print_freq: int,
           flush: bool = False):
    start_time = time.time()
    set_status([model], 'eval')
    if hasattr(data_loader.dataset, 'coco') or hasattr(data_loader.dataset, 'anno_file'):
        coco_data = json.load(open(data_loader.dataset.anno_file, 'r'))
        annotation_results = []
    else:
        raise ValueError('Unsupported dataset type.')
    gt_box_num = [torch.zeros(1, dtype=torch.int, device=device) for _ in range(len(thresholds))]
    pseudo_box_num = [torch.zeros(1, dtype=torch.int, device=device) for _ in range(len(thresholds))]
    box_id_cnt = 0
    for i, (images, masks, annotations) in enumerate(data_loader):
        # To CUDA
        images = images.to(device)
        masks = masks.to(device)
        annotations = [{k: v.to(device) for k, v in t.items()} for t in annotations]
        for gt_label in annotations:
            for c in gt_label['labels']:
                gt_box_num[c.item()] += 1
        # Forward
        out = model(images, masks)
        logits_all, boxes_all = out['logits_all'], out['boxes_all']
        if is_main_process() and (i + 1) % print_freq == 0:
            print('Evaluation : [ ' + str(i + 1) + '/' + str(len(data_loader)) + ' ] ', flush=flush)
        # Get result labels
        results = get_pseudo_labels(logits_all[-1], boxes_all[-1], thresholds)
        for anno, res in zip(annotations, results):
            image_id, orig_image_size = anno['image_id'].item(), anno['orig_size']
            img_h, img_w = orig_image_size.unbind(0)
            scale_fct = torch.stack([img_w, img_h, img_w, img_h])
            converted_boxes = convert_to_xywh(box_cxcywh_to_xyxy(res['boxes'] * scale_fct))
            converted_boxes = converted_boxes.detach().cpu().numpy().tolist()
            for label, box in zip(res['labels'].detach().cpu().numpy().tolist(), converted_boxes):
                annotation_results.append({
                    'id': box_id_cnt,
                    'image_id': image_id,
                    'category_id': label,
                    'iscrowd': 0,
                    'area': box[2] * box[3],
                    'bbox': [box[0], box[1], box[2], box[3]]
                })
                box_id_cnt += 1
                pseudo_box_num[label] += 1
    end_time = time.time()
    total_time_str = str(datetime.timedelta(seconds=int(end_time - start_time)))
    print('GT box number: ' + str([n.item() for n in gt_box_num]), flush=flush)
    print('Result box number: ' + str([n.item() for n in pseudo_box_num]), flush=flush)
    print('Export results finished. Time cost: ' + total_time_str, flush=flush)
    # Save results
    coco_data['annotations'] = annotation_results
    return coco_data
