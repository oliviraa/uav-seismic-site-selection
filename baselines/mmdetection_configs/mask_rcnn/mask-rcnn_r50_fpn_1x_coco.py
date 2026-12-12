_base_ = ['../_base_/models/mask-rcnn_r50_fpn.py', '../_base_/datasets/my_coco_instance.py', '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py']
dataset_type = 'CocoDataset'
data_root = 'data/benchmark/'
classes = ('target',)
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_val.json', metric=['segm'], format_only=False)
test_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root + 'annotations/instances_test.json', metric=['segm'], format_only=False)
default_hooks = dict(checkpoint=dict(_delete_=True, type='CheckpointHook', interval=10, save_best='coco/segm_mAP', rule='greater', max_keep_ckpts=3, save_last=True))
