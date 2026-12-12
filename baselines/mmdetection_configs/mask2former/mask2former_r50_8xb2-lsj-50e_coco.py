_base_ = ['./mask2former_r50_8xb2-lsj-50e_coco-panoptic.py']
backend_args = None
num_things_classes = 1
num_stuff_classes = 0
num_classes = num_things_classes + num_stuff_classes
image_size = (1024, 1024)
batch_augments = [dict(type='BatchFixedSizePad', size=image_size, img_pad_value=0, pad_mask=True, mask_pad_value=0, pad_seg=False)]
data_preprocessor = dict(type='DetDataPreprocessor', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], bgr_to_rgb=True, pad_size_divisor=32, pad_mask=True, mask_pad_value=0, pad_seg=False, batch_augments=batch_augments)
model = dict(data_preprocessor=data_preprocessor, backbone=dict(init_cfg=None, frozen_stages=0), panoptic_head=dict(num_things_classes=num_things_classes, num_stuff_classes=num_stuff_classes, loss_cls=dict(class_weight=[1.0] * num_classes + [0.1])), panoptic_fusion_head=dict(num_things_classes=num_things_classes, num_stuff_classes=num_stuff_classes), test_cfg=dict(panoptic_on=False, instance_on=True, semantic_on=False, max_per_image=100, iou_thr=0.5, filter_low_score=True))
train_pipeline = [dict(type='LoadImageFromFile', to_float32=True, backend_args=backend_args), dict(type='LoadAnnotations', with_bbox=True, with_mask=True), dict(type='RandomFlip', prob=0.5), dict(type='RandomResize', scale=image_size, ratio_range=(0.1, 2.0), resize_type='Resize', keep_ratio=True), dict(type='RandomCrop', crop_size=image_size, crop_type='absolute', recompute_bbox=True, allow_negative_crop=True), dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-05, 1e-05), by_mask=True), dict(type='PackDetInputs')]
test_pipeline = [dict(type='LoadImageFromFile', to_float32=True, backend_args=backend_args), dict(type='Resize', scale=(1333, 800), keep_ratio=True), dict(type='LoadAnnotations', with_bbox=True, with_mask=True), dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]
dataset_type = 'CocoDataset'
data_root = 'data/benchmark/'
classes = ('target',)
train_dataloader = dict(batch_size=4, num_workers=2, persistent_workers=True, sampler=dict(type='DefaultSampler', shuffle=True), batch_sampler=dict(type='AspectRatioBatchSampler'), dataset=dict(type=dataset_type, data_root=data_root, metainfo=dict(classes=classes), ann_file='annotations/instances_train.json', data_prefix=dict(img='images/train'), filter_cfg=dict(filter_empty_gt=True, min_size=32), pipeline=train_pipeline, backend_args=backend_args))
val_dataloader = dict(batch_size=1, num_workers=2, persistent_workers=True, drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False), dataset=dict(type=dataset_type, data_root=data_root, metainfo=dict(classes=classes), ann_file='annotations/instances_val.json', data_prefix=dict(img='images/val'), test_mode=True, pipeline=test_pipeline, backend_args=backend_args))
test_dataloader = dict(batch_size=1, num_workers=2, persistent_workers=True, drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False), dataset=dict(type=dataset_type, data_root=data_root, metainfo=dict(classes=classes), ann_file='annotations/instances_test.json', data_prefix=dict(img='images/test'), test_mode=True, pipeline=test_pipeline, backend_args=backend_args))
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_val.json', metric=['segm'], format_only=False, backend_args=backend_args)
test_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_test.json', metric=['segm'], format_only=False, backend_args=backend_args)
