_base_ = './htc-without-semantic_r50_fpn_1x_coco.py'
model = dict(data_preprocessor=dict(pad_seg=True), roi_head=dict(semantic_roi_extractor=dict(type='SingleRoIExtractor', roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0), out_channels=256, featmap_strides=[8]), semantic_head=None))
train_pipeline = [dict(type='LoadImageFromFile', backend_args={{_base_.backend_args}}), dict(type='LoadAnnotations', with_bbox=True, with_mask=True, with_seg=True), dict(type='Resize', scale=(1333, 800), keep_ratio=True), dict(type='RandomFlip', prob=0.5), dict(type='PackDetInputs')]
default_hooks = dict(checkpoint=dict(_delete_=True, type='CheckpointHook', interval=10, save_best='coco/segm_mAP', rule='greater', max_keep_ckpts=3, save_last=True))
dataset_type = 'CocoDataset'
data_root = 'data/benchmark/'
classes = ('target',)
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_val.json', metric=['segm'], format_only=False)
test_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_test.json', metric=['segm'], format_only=False)
